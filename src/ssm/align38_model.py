"""38Q diagnostic initial-state/no-jitter variants; historical code is untouched."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from src.ssm.plik38_likelihood import features
from src.ssm.kalman_varx_p import _safe_logdet_spd
from src.ssm.trfb38_basis import trf_drive
from src.ssm.bq38_moments import posterior_moments
from src.ssm.trfb38_joint_mstep import joint_statistics
from src.ssm.plik38_profile import packed,unpack,residual_energy
from src.ssm.restart38_kalman import drive_smoother


def score_directions(layout,param,seed,random_count):
    """Unit directions in innovation-scaled regression and relative Q.

    Freeze the diagonal scaling at the audit state, so +/- epsilon remain
    straight lines and the analytic score is dotted with the same vector.
    Coefficient rows use sqrt(q_i), and variance coordinates use q_i. This
    balances the 1/q_i regression curvature without changing either objective.
    """
    from src.stats.geom38_numerics import directions
    q=np.diag(param['Q']);scale=np.ones(layout.dimension)
    scale[:layout.nbeta]=np.broadcast_to(np.sqrt(q)[:,None],layout.beta_shape)[layout.mask]
    scale[layout.groups['Q']]=q
    return [(label,scale*v) for label,v in directions(layout,seed,random_count)]


def initial_distribution(param,phi):
    p,m,_=param['A'].shape;d=p*m
    mean=np.zeros(d);mean[:m]=param['Theta'].reshape(m,-1)@phi[0]
    covariance=10.*np.eye(d);covariance[:m,:m]+=param['Q']
    return dict(mean=mean,covariance=covariance)


def historical_posterior(data,param,guard=None):
    phi=features(data);raw=drive_smoother(data['y'],trf_drive(param['Theta'],phi),param['A'],data['C'],param['Q'],data['R'],guard=guard)
    moments=posterior_moments(raw,phi,1,len(param['Q']));G,H=joint_statistics(moments);N=moments['N_eff']
    return dict(G=G/N,H=H/N,s=np.diag(moments['S_xx'])/N,N=N,
        initial_mean=raw['smoother']['x_smooth'][0].copy(),initial_variance=np.diag(raw['smoother']['P_smooth'][0]).copy(),
        phi0=phi[0].copy(),observed_loglik=float(raw['log_likelihood']))


def evaluate(data,param,initial=None,jitter=True,smooth=False,guard=None):
    """Historical block innovations/RTS with only t0 and jitter selectable.

    No-jitter has no regularization or fallback. SPD failure is unavailable.
    Historical Joseph-equivalent jitter correction is retained verbatim.
    """
    phi=features(data);A,Q=param['A'],param['Q'];p,m,_=A.shape;d=p*m
    C,R,y=data['C'],data['R'],data['y'];T=len(y);Ast=np.hstack(A);g=trf_drive(param['Theta'],phi)
    initial=initial_distribution(param,phi) if initial is None else initial
    if smooth:
        xp=np.empty((T,d));pp=np.empty((T,d,d));xf=np.empty((T,d));pf=np.empty((T,d,d))
    ll=0.;previous_mean=None;previous_cov=None
    for t in range(T):
        if guard and t%25==0:guard()
        if t==0:mean=initial['mean'].copy();minus=initial['covariance'].copy()
        else:
            mean=np.empty(d);mean[:m]=Ast@previous_mean+g[t];mean[m:]=previous_mean[:-m]
            top=Ast@previous_cov;minus=np.empty((d,d));minus[:m,:m]=top@Ast.T+Q
            minus[:m,m:]=top[:,:d-m];minus[m:,:m]=minus[:m,m:].T;minus[m:,m:]=previous_cov[:d-m,:d-m]
        minus=.5*(minus+minus.T);innovation=y[t]-C@mean[:m];rawS=C@minus[:m,:m]@C.T+R
        S=_safe_logdet_spd(rawS)[0] if jitter else .5*(rawS+rawS.T)
        factor=cho_factor(S,lower=True,check_finite=False);L=minus[:,:m]@C.T;K=cho_solve(factor,L.T,check_finite=False).T
        ll-=.5*(len(C)*np.log(2*np.pi)+2*np.log(np.diag(factor[0])).sum()+innovation@cho_solve(factor,innovation,check_finite=False))
        previous_mean=mean+K@innovation
        covariance=minus-K@L.T-K@(S-rawS)@K.T;previous_cov=.5*(covariance+covariance.T)
        if smooth:xp[t],pp[t],xf[t],pf[t]=mean,minus,previous_mean,previous_cov
    if not np.isfinite(ll):raise FloatingPointError('Nonfinite audit likelihood')
    if not smooth:return float(ll)
    means=xf.copy();covs=pf;lag=np.zeros((T,m,d))
    for t in range(T-2,-1,-1):
        if guard and t%25==0:guard()
        cross=np.empty((d,d));cross[:,:m]=pf[t]@Ast.T;cross[:,m:]=pf[t,:,:d-m]
        J=cho_solve(cho_factor(pp[t+1],lower=True,check_finite=False),cross.T,check_finite=False).T
        lag[t+1]=(covs[t+1]@J.T)[:m]
        means[t]=xf[t]+J@(means[t+1]-xp[t+1]);covs[t]=pf[t]+J@(covs[t+1]-pp[t+1])@J.T
        covs[t]=.5*(covs[t]+covs[t].T)
    raw=dict(smoother=dict(x_smooth=means,P_smooth=covs,P_lag_one=lag))
    moments=posterior_moments(raw,phi,1,m);G,H=joint_statistics(moments);N=moments['N_eff']
    return dict(G=G/N,H=H/N,s=np.diag(moments['S_xx'])/N,N=N,
        initial_mean=means[0].copy(),initial_variance=np.diag(covs[0]).copy(),phi0=phi[0].copy(),observed_loglik=float(ll))


def auxiliary(param,post):
    q=np.diag(param['Q']);m=len(q);beta=packed(param);energy=residual_energy(post,beta)
    trans=float(-.5*post['N']*np.sum(np.log(2*np.pi*q)+energy/q))
    mean=np.zeros(len(post['initial_mean']));mean[:m]=param['Theta'].reshape(m,-1)@post['phi0']
    variance=np.full(len(mean),10.);variance[:m]+=q
    square=post['initial_variance']+(post['initial_mean']-mean)**2
    init=float(-.5*np.sum(np.log(2*np.pi*variance)+square/variance))
    return dict(init=init,trans=trans,full=init+trans)


def auxiliary_change(param,reference,post):
    """Q(param)-Q(reference), algebraically centered to avoid cancellation.

    These are exact objective differences, not linearized scores. In particular,
    the quadratic coefficient change and nonlinear variance/log terms remain.
    """
    beta0=packed(reference);delta=packed(param)-beta0
    q0=np.diag(reference['Q']);q=np.diag(param['Q']);dq=q-q0
    energy0=residual_energy(post,beta0)
    de=2*np.sum(delta*(beta0@post['G']-post['H'].T),axis=1)+np.sum((delta@post['G'])*delta,axis=1)
    trans=float(-.5*post['N']*np.sum(np.log1p(dq/q0)+(de*q0-energy0*dq)/(q*q0)))
    m=len(q);mean0=reference['Theta'].reshape(m,-1)@post['phi0']
    dm=(param['Theta']-reference['Theta']).reshape(m,-1)@post['phi0']
    difference=post['initial_mean'][:m]-mean0
    square0=post['initial_variance'][:m]+difference**2;ds=dm**2-2*difference*dm
    v0=10+q0;v=10+q
    init=float(-.5*np.sum(np.log1p(dq/v0)+(ds*v0-square0*dq)/(v*v0)))
    return dict(init=init,trans=trans,full=init+trans)


def scores(param,post,layout):
    """Analytic derivatives of frozen-posterior auxiliary terms, not of E-step."""
    beta=packed(param);q=np.diag(param['Q']);N=post['N'];m=len(q)
    beta_gradient=N*(post['H'].T-beta@post['G'])/q[:,None]
    energy=residual_energy(post,beta);qgradient=.5*N*(energy/q**2-1/q)
    transition=np.r_[beta_gradient[layout.mask],qgradient]
    mean=param['Theta'].reshape(m,-1)@post['phi0'];difference=post['initial_mean'][:m]-mean;variance=10+q
    theta_gradient=np.outer(difference/variance,post['phi0'])
    initial_beta=np.zeros_like(beta);initial_beta[:,layout.p*m:]=theta_gradient
    initial_q=.5*((post['initial_variance'][:m]+difference**2)/variance**2-1/variance)
    initial=np.r_[initial_beta[layout.mask],initial_q]
    return dict(init=initial,trans=transition,full=initial+transition)
