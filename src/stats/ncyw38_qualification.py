"""Fixed synthetic qualification, independent of all 38I production outcomes."""
import numpy as np
from src.varx.ncyw38_moments import gls_projection,features,design,fit_moments,ORACLE,NAIVE,NC
from src.ssm.trfb38_basis import gaussian_basis,reconstruct_B
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data


def proxy_noise_diagnostics(proxy,x):
    epsilon=proxy['z']-x; V=proxy['V']; T=len(x)
    empirical=np.cov(epsilon,rowvar=False,bias=True)
    vnorm=float(np.linalg.norm(V)); norm=max(vnorm,1e-30); trace=float(np.trace(V))
    machine_bound=64*np.finfo(float).eps*max(float(np.mean(np.sum(x*x,axis=1))),1.)
    expected_cov_rms=np.sqrt((trace**2+np.sum(V**2))/T)/norm
    relative=float(np.linalg.norm(empirical-V)/norm) if vnorm>0 else np.nan
    row=dict(proxy_noise_cov_relative_error=relative,proxy_noise_cov_sampling_RMS=expected_cov_rms,
        covariance_check_pass=bool(np.linalg.norm(empirical-V)<=5*expected_cov_rms*norm+machine_bound),validation_only=True)
    lag_cov=[]
    for h in range(1,11):
        covariance=epsilon[h:].T@epsilon[:-h]/(T-h)
        value=float(np.linalg.norm(covariance)); rms=trace/np.sqrt(T-h)
        row[f'proxy_noise_lag{h}_norm']=value
        row[f'proxy_noise_lag{h}_relative_norm']=value/norm
        row[f'proxy_noise_lag{h}_check_pass']=bool(value<=5*rms+machine_bound)
        lag_cov.append(covariance)
    row['white_noise_check_pass']=all(row[f'proxy_noise_lag{h}_check_pass'] for h in range(1,11))
    return dict(row=row,empirical_covariance=empirical,lag_covariances=np.asarray(lag_cov))


def controlled_case(T=20000,seed=380900):
    rng=np.random.default_rng(seed); m,ny,p=4,8,2
    A=np.zeros((p,m,m)); A[0]=.45*np.eye(m); A[1]=-.12*np.eye(m)
    A[0,1,0]=.20; A[1,3,2]=.08
    C=np.linalg.qr(rng.normal(size=(ny,m)),mode='reduced')[0]
    theta=rng.normal(0,.12,(m,1,4)); B=reconstruct_B(theta,gaussian_basis())
    burn=300; u=rng.normal(size=(T+burn,1)); Q=.5*np.eye(m)
    sim=generate_ssm_varx_p_data(A,B,u,Q,np.zeros((ny,ny)),C=C,burn_in=burn,random_seed=seed+100)
    phi=features(sim['u'],u[burn-20:burn]); noise=rng.normal(size=(T,ny))
    return dict(A=A,B=B,Theta=theta,C=C,Q=Q,phi=phi,x=sim['x'],u=sim['u'],noise=noise,
        y_clean=sim['x']@C.T,input_prehistory=u[burn-20:burn],p=p)


def increasing_noise_check():
    # Predeclared qualification seeds/noise levels; never adjusted using the
    # production networks or used to select any numerical production parameter.
    rows=[]; oracle_error=0.; zero_error=0.
    for seed in (380900,380901,380902):
        data=controlled_case(seed=seed); p=data['p']; first=2*p
        oracle=fit_moments(data['x'],data['phi'],np.zeros((4,4)),p,first,ORACLE)
        raw=design(data['x'],data['phi'],p,first)
        direct=np.linalg.lstsq(raw['regressors'],raw['response'],rcond=None)[0].T
        oracle_error=max(oracle_error,float(np.linalg.norm(oracle['theta']-direct)/max(1,np.linalg.norm(direct))))
        for level in (0.,.5,2.):
            R=level*np.eye(8); y=data['y_clean']+np.sqrt(level)*data['noise']
            projected=gls_projection(y,data['C'],R)
            naive=fit_moments(projected['z'],data['phi'],projected['V'],p,first,NAIVE)
            corrected=fit_moments(projected['z'],data['phi'],projected['V'],p,first,NC)
            if level==0:
                zero_error=max(zero_error,float(np.max(abs(naive['theta']-corrected['theta']))))
            rows.append(dict(seed=seed,measurement_variance=level,NAIVE_A_error=float(np.linalg.norm(naive['A']-data['A'])),
                NC_A_error=float(np.linalg.norm(corrected['A']-data['A'])),WC_error=projected['row']['WC_identity_error']))
    moderate=np.mean([r['NC_A_error'] for r in rows if r['measurement_variance']==.5])<np.mean([r['NAIVE_A_error'] for r in rows if r['measurement_variance']==.5])
    high=np.mean([r['NC_A_error'] for r in rows if r['measurement_variance']==2.])<np.mean([r['NAIVE_A_error'] for r in rows if r['measurement_variance']==2.])
    return dict(passed=bool(oracle_error<1e-10 and zero_error==0 and moderate and high),
        oracle_direct_LS_relative_error=oracle_error,R_zero_NC_NAIVE_max_difference=zero_error,
        moderate_noise_aggregate_direction=bool(moderate),high_noise_aggregate_direction=bool(high),
        fixed_T=20000,fixed_seeds=[380900,380901,380902],fixed_noise_variances=[0.,.5,2.],rows=rows)
