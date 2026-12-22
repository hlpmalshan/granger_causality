"""Observable diagnostics for frozen 40C/40D trajectories."""
import numpy as np
from scipy.linalg import cholesky, cho_factor, cho_solve, solve_triangular
from scipy.stats import kendalltau, spearmanr
from src.ssm.fwl40_moments import geometry
from src.ssm.kalman_varx_p import _safe_logdet_spd
from src.ssm.ov40_innovations import whiteness
from src.ssm.restart38_kalman import companion, drive_smoother
from src.ssm.trfb38_basis import trf_drive

EPS = 1e-12
HORIZONS = (1, 2, 5, 10, 20)


def norm(x):
    return float(np.linalg.norm(x))


def relative(current, previous, floor=1.):
    return norm(current-previous)/(floor+norm(previous))


def rank(x, y):
    return float(spearmanr(x, y).statistic) if np.ptp(x) and np.ptp(y) else np.nan


def jaccard(x, y, fraction):
    k = int(np.ceil(fraction*len(x)))
    a, b = (set(np.argsort(-v, kind='stable')[:k]) for v in (x,y))
    return len(a & b)/len(a | b)


def edge_scores(A):
    return np.linalg.norm(A, axis=0)[~np.eye(A.shape[1], dtype=bool)]


def structure(current, previous):
    active, old = current > EPS, previous > EPS
    return dict(edge_group_norm_relative_change=relative(current,previous,EPS),
        edge_rank_Spearman=rank(current,previous),
        edge_rank_Kendall=float(kendalltau(current,previous).statistic),
        active_group_count=int(active.sum()), support_entry_count=int((active & ~old).sum()),
        support_exit_count=int((~active & old).sum()),
        edge_norm_concentration=float(np.sum(current**2)/(EPS+current.sum()**2)),
        **{f'top_{p}_percent_Jaccard':jaccard(current,previous,p/100) for p in (5,10,20)})


def spectrum(matrix, transitions):
    v = np.maximum(np.linalg.eigvalsh((matrix+matrix.T)*.5),0)
    w = v/v.sum() if v.sum() else v
    return dict(minimum_eigenvalue=float(v[0]), maximum_eigenvalue=float(v[-1]),
        trace=float(v.sum()), effective_rank=float(np.exp(-np.sum(w[w>0]*np.log(w[w>0])))) if v.sum() else 0.,
        condition_number=float(v[-1]/v[0]) if v[0]>0 else np.inf,
        minimum_eigenvalue_per_transition=float(v[0]/transitions),
        eigenvalues=v.tolist(), normalized_eigenvalue_spectrum=w.tolist())


def gram_rows(post, raw, pf):
    m=post['moments']
    Z=raw['smoother']['x_smooth'][:-1]
    residual=Z-m['U'][1:]@pf['k']
    mean=residual.T@residual
    cov=raw['smoother']['P_smooth'][:-1].sum(axis=0)
    np.testing.assert_allclose(mean+cov,pf['gram'],rtol=1e-9,atol=1e-8)
    rows=[dict(block=k,**spectrum(v,m['N_eff'])) for k,v in
          [('original',m['S_XX']),('residualized',pf['gram']),('mean',mean),('covariance',cov)]]
    return geometry(m,pf),rows


def directions(pf, n):
    scale=np.sqrt(np.maximum(np.diag(pf['gram'])/n,EPS))
    values, vectors=np.linalg.eigh(pf['gram']/np.outer(scale,scale))
    return scale, values/values[-1], vectors


def directional(A_step,A_net,basis,threshold):
    scale,values,vectors=basis
    step=(np.hstack(A_step)*scale)@vectors
    net=(np.hstack(A_net)*scale)@vectors
    weak=values<threshold
    w,s=norm(step[:,weak]),norm(step[:,~weak])
    np.testing.assert_allclose(w*w+s*s,norm(np.hstack(A_step)*scale)**2,atol=1e-12)
    return dict(weak_subspace_dimension=int(weak.sum()),strong_subspace_dimension=int((~weak).sum()),
        weak_direction_movement=w,strong_direction_movement=s,weak_movement_fraction=w*w/(w*w+s*s+EPS),
        dimension_adjusted_weak_movement=w/np.sqrt(max(1,weak.sum())),
        dimension_adjusted_strong_movement=s/np.sqrt(max(1,(~weak).sum())),
        net_weak_displacement=norm(net[:,weak]),net_strong_displacement=norm(net[:,~weak]))


def compensation(delta_A,delta_theta,m):
    a=np.hstack(delta_A);b=delta_theta.reshape(len(a),-1)
    ea=float(np.sum((a@m['S_XX'])*a))
    eb=float(np.sum((b@m['S_UU'])*b))
    cross=float(np.sum((a@m['S_XU'])*b))
    combined=ea+eb+2*cross
    return dict(recurrent_change_energy=ea,exogenous_change_energy=eb,cross_energy=cross,
        combined_prediction_change_energy=combined,
        AB_compensation_alignment=-cross/(np.sqrt(ea*eb)+EPS) if min(ea,eb)>EPS else np.nan,
        AB_cancellation_ratio=1-combined/(ea+eb+EPS) if min(ea,eb)>EPS else np.nan)


def forecast_means(filtered,F,g,C,h):
    """Each row starts at a filtered time t and uses only future inputs."""
    m=len(C.T)
    state=filtered[:-h].copy()
    for k in range(1,h+1):
        state=state@F.T
        state[:,:m]+=g[k:len(g)-h+k]
    return state[:,:m]@C.T


def filter_predictions(y,g,A,C,Q,R,guard=None):
    """Historical block filter arithmetic with the forecast readouts retained."""
    p,m,_=A.shape;d=p*m;Ast=np.hstack(A);ny=len(C)
    mean=np.zeros(d);cov=10.*np.eye(d)
    filtered=np.empty((len(y),d));covs=np.empty((len(y),d,d))
    residuals=np.empty_like(y);normalized=np.empty_like(y)
    logdet=np.empty(len(y));quadratic=np.empty(len(y));ll=0.
    Qaug=np.zeros((d,d));Qaug[:m,:m]=Q
    for t,observation in enumerate(y):
        if guard and t%25==0:
            guard()
        if t==0:
            prediction=mean.copy();prediction[:m]+=g[t];minus=cov+Qaug
        else:
            prediction=np.r_[Ast@mean+g[t],mean[:-m]]
            top=Ast@cov;minus=np.empty_like(cov)
            minus[:m,:m]=top@Ast.T+Q
            minus[:m,m:]=top[:,:d-m]
            minus[m:,:m]=minus[:m,m:].T
            minus[m:,m:]=cov[:d-m,:d-m]
        minus=.5*(minus+minus.T)
        innovation=observation-C@prediction[:m]
        rawS=C@minus[:m,:m]@C.T+R
        S,_=_safe_logdet_spd(rawS)
        factor=cho_factor(S,lower=True,check_finite=False)
        cross=minus[:,:m]@C.T
        gain=cho_solve(factor,cross.T,check_finite=False).T
        mean=prediction+gain@innovation
        cov=minus-gain@cross.T-gain@(S-rawS)@gain.T
        cov=.5*(cov+cov.T)
        filtered[t],covs[t]=mean,cov
        residuals[t]=innovation
        normalized[t]=solve_triangular(factor[0],innovation,lower=True,check_finite=False)
        logdet[t]=2*float(np.log(factor[0].diagonal()).sum())
        quadratic[t]=innovation@cho_solve(factor,innovation,check_finite=False)
        ll-=.5*(ny*np.log(2*np.pi)+logdet[t]+quadratic[t])
    return dict(x_filt=filtered,P_filt=covs), residuals, normalized,logdet,quadratic,ll


def validation(data,param,phi,guard=None,horizons=HORIZONS,return_latent=False):
    A,theta,Q=(param[k] for k in ('A','Theta','Q'))
    C,R,y=(data[k] for k in ('C','R','y'))
    g=trf_drive(theta,phi)
    m=len(Q);raw=None
    try:
        if return_latent:
            raise np.linalg.LinAlgError('Use the full smoother for latent readouts')
        f,errors,normalized,logs,quadratic,ll=filter_predictions(y,g,A,C,Q,R,guard)
    except np.linalg.LinAlgError:
        raw=drive_smoother(y,g,A,C,Q,R,full=True,guard=guard)
        f=raw['filter'];errors=y-f['x_pred'][:,:m]@C.T
        normalized=np.empty_like(y);logs=[];quadratic=[]
        for t,e in enumerate(errors):
            S,_=_safe_logdet_spd(C@f['P_pred'][t,:m,:m]@C.T+R)
            L=cholesky(S,lower=True)
            normalized[t]=solve_triangular(L,e,lower=True)
            logs.append(2*np.log(L.diagonal()).sum())
            quadratic.append(normalized[t]@normalized[t])
        ll=float(raw['log_likelihood'])
    np.testing.assert_allclose(ll,-.5*(y.size*np.log(2*np.pi)+sum(logs)+sum(quadratic)),rtol=1e-9)
    e=normalized-normalized.mean(axis=0)
    u=phi-phi.mean(axis=0)
    sd=np.outer(np.maximum(e.std(axis=0),EPS),np.maximum(u.std(axis=0),EPS))
    autocorr=[];crosscorr=[]
    for h in range(21):
        z=e[h:]; previous=e[:len(e)-h]; inputs=u[:len(u)-h]
        autocorr.append(norm(z.T@previous/len(z)))
        crosscorr.append(norm((z.T@inputs/len(z))/sd))
    F=companion(A); H=np.zeros((len(C),len(F)));H[:,:m]=C
    W=np.zeros_like(F);W[:m,:m]=Q
    predictive={}
    for h in horizons:
        predicted=forecast_means(f['x_filt'],F,g,C,h)
        err=y[h:]-predicted
        power=np.linalg.matrix_power(F,h); mapping=H@power
        noise=np.zeros_like(F)
        for _ in range(h):
            noise=F@noise@F.T+W
        S=(mapping@f['P_filt'][:-h])@mapping.T+H@noise@H.T+R
        L=np.linalg.cholesky((S+S.transpose(0,2,1))*.5)
        z=np.linalg.solve(L,err[...,None])[...,0]
        nll=.5*np.mean(np.sum(z*z,axis=1)+2*np.log(np.diagonal(L,axis1=1,axis2=2)).sum(axis=1)+len(C)*np.log(2*np.pi))
        predictive[h]=dict(prediction_NMSE=norm(err)**2/max(norm(y[h:]-y[h:].mean(axis=0))**2,EPS),
                           prediction_NLL=float(nll))
    result=dict(likelihood_per_time=ll/len(y),whiteness=whiteness(errors),
        innovation_mean=normalized.mean(axis=0).tolist(), innovation_covariance_calibration=norm(e.T@e/len(e)-np.eye(len(C))),
        innovation_autocorrelation=autocorr,innovation_stimulus_cross_correlation=crosscorr,
        log_determinant_term=float(np.mean(logs)),quadratic_prediction_error_term=float(np.mean(quadratic)),
        prediction=predictive)
    if return_latent:
        return result, raw['smoother']['x_smooth'][:,:m].copy()
    return result
