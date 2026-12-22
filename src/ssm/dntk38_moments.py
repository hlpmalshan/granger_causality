"""One exact historical smoother; full second moments, no parameter feedback."""
import time
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from src.ssm.restart38_kalman import drive_smoother
from src.ssm.bq38_moments import posterior_moments,residual_covariance
from src.ssm.trfb38_joint_mstep import joint_statistics,solve_target
from src.ssm.trfb38_basis import gaussian_basis,trf_features,trf_drive,reconstruct_B
from src.ssm.hybrid_gp_refit import array_hash

MOMENT_KEYS=('S_XX','S_Xx','S_xx','S_XU','S_Ux','S_UU','U')


class ReplayFailure(RuntimeError):
    category='POSTERIOR_MOMENT_REPLAY_FAILURE'


def relative(a,b):
    return float(np.linalg.norm(a-b)/max(np.finfo(float).tiny,np.linalg.norm(b)))


def replay(moments,G,H,q,probe_A,probe_Theta):
    m=len(q); d=len(moments['S_XX']); n=moments['N_eff']
    ordinary=cho_solve(cho_factor(G,lower=True),H)
    historical=[]
    for i in range(m):
        local={**moments,'S_Xx':moments['S_Xx'][:,i:i+1],'S_Ux':moments['S_Ux'][:,i:i+1]}
        mean,_,_=solve_target(local,q[i,i],np.zeros((d,d)),posterior_jitter=0.,diagnostics=False)
        historical.append(mean[:,0])
    historical=np.stack(historical,axis=1)
    packed=np.hstack((np.hstack(probe_A),probe_Theta.reshape(m,-1)))
    quadratic=np.diag(moments['S_xx'])/n-2*np.sum(packed*H.T,axis=1)+np.sum((packed@G)*packed,axis=1)
    canonical=np.diag(residual_covariance(moments,np.hstack(probe_A),probe_Theta.reshape(m,-1)))
    return dict(historical_replay_error=relative(ordinary,historical),historical_objective_error=relative(quadratic,canonical),
        replay_definition='same historical joint solver, zero A prior/jitter, fixed regime Q, unpenalized A/B; not equality to penalized final ARD coefficients',
        unregularized_coefficients=ordinary)


def smooth(y,u,prehistory,A,Theta,B,Q,C,R,cfg,guard=None,saved_mean=None):
    started=time.perf_counter(); basis=gaussian_basis()
    np.testing.assert_array_equal(reconstruct_B(Theta,basis),B)
    phi=trf_features(np.vstack((prehistory,u)),basis)[-len(u):]
    raw=drive_smoother(y,trf_drive(Theta,phi),A,C,Q,R,cfg['solver'],False,guard=guard,prefix='38K_FROZEN_POSTERIOR')
    posterior_seconds=time.perf_counter()-started; timer=time.perf_counter()
    moments=posterior_moments(raw,phi,1,len(Q)); n=moments['N_eff']; m=len(Q); p=len(A)
    if n!=len(y)-1 or n!=cfg['historical_N_eff']:
        raise ReplayFailure('Historical t=1..T-1 transition convention changed')
    gram,cross=joint_statistics(moments); G,H=gram/n,cross/n
    diagnostics=replay(moments,G,H,Q,A,Theta)
    # Independent time-wise expected quadratic, including every covariance term.
    means=raw['smoother']['x_smooth']; covariance=raw['smoother']['P_smooth']; lag=raw['smoother']['P_lag_one']
    beta=np.hstack(A); residual=means[1:,:m]-means[:-1]@beta.T-phi[1:]@Theta.reshape(m,-1).T
    direct=np.zeros(m)
    minimum=np.inf; maximum=0.
    for t in range(1,len(y)):
        if guard and t%25==0:
            guard()
        variance=np.diag(covariance[t,:m,:m])+np.sum((beta@covariance[t-1])*beta,axis=1)-2*np.sum(beta*lag[t,:m],axis=1)
        direct+=residual[t-1]**2+variance
    full=np.hstack((beta,Theta.reshape(m,-1)))
    from_G=np.diag(moments['S_xx'])/n-2*np.sum(full*H.T,axis=1)+np.sum((full@G)*full,axis=1)
    eigen=np.linalg.eigvalsh(G); mean_error=relative(means[:,:m],saved_mean) if saved_mean is not None else 0.
    symmetry=relative(G,G.T)
    diagnostics.update(N_eff=n,historical_N_eff=cfg['historical_N_eff'],posterior_moment_N_eff=n,
        moment_boundary_rule='historical t=1..T-1; previous full companion incl. initial latent lags; exact q20 observed-input prehistory; divide summed statistics by N',
        G_symmetry_error=symmetry,G_min_eig=float(eigen[0]),G_max_eig=float(eigen[-1]),G_condition=float(eigen[-1]/eigen[0]),
        direct_expected_quadratic_error=relative(from_G,direct/n),saved_smoothed_mean_replay_error=mean_error,
        posterior_load_or_smoother_runtime=posterior_seconds,moment_construction_runtime=time.perf_counter()-timer,
        E_steps=1,Q_updated=False,posterior_mean_products_only=False)
    checks=(symmetry<=cfg['replay_tolerance'],eigen[0]>=-cfg['replay_tolerance']*max(1.,abs(eigen[-1])),
        diagnostics['historical_replay_error']<=cfg['replay_tolerance'],diagnostics['historical_objective_error']<=cfg['replay_tolerance'],
        diagnostics['direct_expected_quadratic_error']<=cfg['replay_tolerance'],mean_error<=cfg['replay_tolerance'])
    if not all(checks):
        raise ReplayFailure('Frozen historical posterior replay failed: '+str({k:v for k,v in diagnostics.items() if k!='unregularized_coefficients'}))
    cross_lags=lag[:,:m,:p*m].reshape(len(y),m,p,m).transpose(0,2,1,3).copy()
    # t=0 has no previous companion in the historical filter. Its represented
    # initial latent lags live inside P_0; the p-th preinitial lag is outside
    # that initial state and is unavailable, not a zero covariance.
    cross_lags[0]=np.nan
    for k in range(1,p):
        cross_lags[0,k-1]=covariance[0,:m,k*m:(k+1)*m]
    arrays=dict(state_mean=means[:,:m].copy(),companion_mean=means.copy(),state_covariance=covariance[:,:m,:m].copy(),
        initial_companion_covariance=covariance[0].copy(),cross_covariances_1to5=cross_lags,
        phi=phi,G=G,H=H,N_eff=np.array(n,dtype=np.int64),**{k:np.asarray(moments[k]) for k in MOMENT_KEYS})
    identity={k:array_hash(np.asarray(v)) for k,v in dict(y=y,u=u,input_prehistory=prehistory,A=A,Theta=Theta,B=B,Q=Q,C=C,R=R).items()}
    diagnostics.pop('unregularized_coefficients')
    return dict(arrays=arrays,info=dict(diagnostics=diagnostics,parameter_input_SHA256=identity,
        one_E_step=True,observed_log_likelihood=float(raw['log_likelihood']),true_states_supplied_to_smoother=False,
        initial_cross_covariance_policy='t0 lags1..p-1 from initial companion covariance; lag p unavailable/NaN and unused by historical transitions',
        runtime_fallback=bool(raw.get('runtime_fallback',False)),fallback_reason=raw.get('fallback_reason')))
