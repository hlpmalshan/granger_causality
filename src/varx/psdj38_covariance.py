"""38J: conditional errors-in-variables covariance shrinkage, with no truth input.

Chen et al., arXiv:0907.4698, finite-dimensional equations 19 and 23.
Moments use 1/N and no centering/intercept, matching 38I and the protocol.
"""
import time
import numpy as np
from scipy.linalg import cho_factor,cho_solve,solve_triangular
from src.varx.ncyw38_moments import sym,design
from src.ssm.trfb38_basis import reconstruct_B,gaussian_basis

PSD='NC_NEAREST_PSD'
OAS='NC_OAS_WHITENED'
RBLW='NC_RBLW_WHITENED'
ISO='NC_BCV_ISO'
DIAG='NC_BCV_DIAG'
METHODS=(PSD,OAS,RBLW,ISO,DIAG)
GRID=np.arange(101,dtype=float)/100


def relative(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),np.finfo(float).tiny))


def residualize(L,phi):
    """Training-only clean projection; fail visibly rather than ridge clean F."""
    n=len(L); F=sym(phi.T@phi/n); cross=L.T@phi/n
    M=cho_solve(cho_factor(F,lower=True),cross.T).T
    q=L-phi@M.T; S=sym(q.T@q/n)
    moment=sym(L.T@L/n-M@cross.T)
    return dict(F=F,C_phi=cross,M_phi=M,q=q,S_q=S,
        residualization_relative_error=relative(S,moment),F_machine_correction=0.)


def prepare(z,phi,V,p=5,first_t=10):
    start=time.perf_counter(); rows=design(z,phi,p,first_t)
    X,Z=rows['regressors'],rows['response']; n=len(X); d=p*z.shape[1]
    timer=time.perf_counter(); part=residualize(X[:,:d],X[:,d:]); residual_seconds=time.perf_counter()-timer
    timer=time.perf_counter(); D=np.kron(np.eye(p),V); LD=np.linalg.cholesky(D)
    whitened=solve_triangular(LD,part['q'].T,lower=True).T
    S=sym(whitened.T@whitened/n); identity=solve_triangular(LD,D,lower=True)
    identity=solve_triangular(LD,identity.T,lower=True).T
    whitening_seconds=time.perf_counter()-timer
    Srr=sym(X.T@X/n); Szr=Z.T@X/n
    raw=sym(S-np.eye(d)); reconstructed=reconstruct(raw,part,LD)
    correction=np.zeros_like(Srr); correction[:d,:d]=D
    return dict(**part,X=X,Z=Z,L=X[:,:d],phi=X[:,d:],D=D,LD=LD,S_total=S,H_raw=raw,
        Srr=Srr,Szr=Szr,p=p,m=z.shape[1],N_eff=n,
        row=dict(N_eff=n,residualization_relative_error=part['residualization_relative_error'],
            whitening_identity_error=float(np.linalg.norm(identity-np.eye(d))),
            raw_Schur_reconstruction_relative_error=relative(reconstructed,Srr-correction),
            F_min_eig=float(np.linalg.eigvalsh(part['F'])[0]),F_machine_correction=0.,
            residualization_runtime=residual_seconds,whitening_runtime=whitening_seconds,
            preparation_runtime=time.perf_counter()-start))


def reconstruct(Hwhite,part,LD):
    H=sym(LD@Hwhite@LD.T); cross,F,M=(part[k] for k in ('C_phi','F','M_phi'))
    return np.block([[sym(H+M@cross.T),cross],[cross.T,F]])


def formula_rho(S,n,method):
    """Exact finite-d formulas; no large-d 2/d approximation."""
    d=len(S); scale=float(np.max(abs(S))); normal=S/scale if scale else S
    t=float(np.trace(normal)); t2=float(np.sum(normal*normal)); gap=t2-t*t/d
    if gap<=64*np.finfo(float).eps*max(t2,t*t/d):
        return 1.
    if method==OAS:
        rho=((1-2/d)*t2+t*t)/((n+1-2/d)*gap)
    elif method==RBLW:
        rho=(((n-2)/n)*t2+t*t)/((n+2)*gap)
    else:
        raise ValueError('Unregistered shrinkage formula')
    return float(np.clip(rho,0,1))


def safety(H,condition_limit=1e4):
    H=sym(H); eigen,U=np.linalg.eigh(H); floor=max(float(eigen[-1]),1e-12)/condition_limit
    adjusted=np.maximum(eigen,floor); used=bool(np.any(eigen<floor))
    out=sym((U*adjusted)@U.T) if used else H.copy()
    return out,dict(psd_repair_used=used,n_repaired_eigenvalues=int(np.sum(eigen<floor)),
        relative_frobenius_repair=relative(out,H),safety_floor=floor)


def folds(n,guard=25,k=5):
    if n<k:
        raise ValueError('Five nonempty contiguous folds required')
    result=[]
    for f,validation in enumerate(np.array_split(np.arange(n),k)):
        lo=max(0,int(validation[0])-guard); hi=min(n,int(validation[-1])+guard+1)
        train=np.r_[np.arange(lo),np.arange(hi,n)]
        if not len(train):
            raise ValueError('No guarded training observations remain')
        result.append((f,train,validation,lo,hi))
    return result


def target(S,diagonal=False,bcv=False):
    if diagonal:
        return np.diag(np.maximum(np.diag(S),1+1e-8))
    mu=float(np.trace(S)/len(S))
    return np.eye(len(S))*max(mu,1+1e-8) if bcv else np.eye(len(S))*mu


def admissible(eigen,limit):
    return bool(np.isfinite(eigen).all() and eigen[0]>0 and eigen[-1]/eigen[0]<=limit*(1+1e-12))


def blocked_cv(L,phi,LD,diagonal=False,condition_limit=1e4,guard=25,check=None):
    """Truth-free five-fold covariance risk; no repairs during admissibility."""
    started=time.perf_counter(); d=L.shape[1]; losses=[]
    for f,train,val,lo,hi in folds(len(L),guard):
        if check:
            check()
        part=residualize(L[train],phi[train]); M=part['M_phi']
        qt=solve_triangular(LD,part['q'].T,lower=True).T
        qv=solve_triangular(LD,(L[val]-phi[val]@M.T).T,lower=True).T
        S=sym(qt.T@qt/len(train)); Sv=sym(qv.T@qv/len(val)); T=target(S,diagonal,True)
        # ISO shares eigenvectors across the complete fixed grid.
        eig=np.linalg.eigvalsh(S) if not diagonal else None
        for rho in GRID:
            total=sym((1-rho)*S+rho*T)
            e=np.linalg.eigvalsh(total)-1 if diagonal else (1-rho)*eig+rho*T[0,0]-1
            valid=admissible(e,condition_limit)
            loss=float(np.sum((total-Sv)**2)/np.sum(Sv**2))
            losses.append(dict(fold=f,rho=float(rho),loss=loss,admissible=valid,
                latent_min_eig=float(e[0]),latent_max_eig=float(e[-1]),
                latent_condition_number=float(e[-1]/e[0]) if e[0]>0 else np.inf,
                train_N=len(train),validation_N=len(val),validation_first_index=int(val[0]),validation_last_index=int(val[-1]),
                excluded_first_index=lo,excluded_last_index=hi-1,guard=guard,validation_projection='TRAINING_ONLY'))
    summary=[]
    for j,rho in enumerate(GRID):
        rows=[losses[f*len(GRID)+j] for f in range(5)]; v=np.array([r['loss'] for r in rows])
        summary.append(dict(rho=float(rho),mean_loss=float(v.mean()),SE=float(v.std(ddof=1)/np.sqrt(5)),
            globally_admissible=all(r['admissible'] for r in rows)))
    eligible=[r for r in summary if r['globally_admissible']]
    if not eligible:
        return dict(rho=np.nan,status='BCV_NO_ADMISSIBLE_RHO',losses=losses,summary=summary,runtime=time.perf_counter()-started)
    minimum=min(eligible,key=lambda r:(r['mean_loss'],r['rho'])); threshold=minimum['mean_loss']+minimum['SE']
    chosen=max(r['rho'] for r in eligible if r['mean_loss']<=threshold)
    return dict(rho=chosen,rho_min=minimum['rho'],minimum_loss=minimum['mean_loss'],SE_min=minimum['SE'],
        one_SE_threshold=threshold,status='SELECTED',losses=losses,summary=summary,runtime=time.perf_counter()-started)


def coefficients(gram,cross,p,m):
    start=time.perf_counter(); theta=cho_solve(cho_factor(sym(gram),lower=True),cross.T).T
    A=np.stack([theta[:,k*m:(k+1)*m] for k in range(p)])
    theta_B=theta[:,p*m:]; Theta=theta_B.reshape(m,-1,4)
    return dict(A=A,Theta_B=theta_B,Theta=Theta,B=reconstruct_B(Theta,gaussian_basis()),theta=theta,
        solve_runtime=time.perf_counter()-start)


def fit(prepared,method,condition_limit=1e4,guard=25,check=None):
    if method not in METHODS:
        raise ValueError('Unregistered 38J covariance method')
    started=time.perf_counter(); S=prepared['S_total']; d=len(S); cv=None; rho=0.
    if method in (ISO,DIAG):
        cv=blocked_cv(prepared['L'],prepared['phi'],prepared['LD'],method==DIAG,condition_limit,guard,check)
        rho=cv['rho']
        if not np.isfinite(rho):
            return failed(prepared,method,cv['status'],cv,time.perf_counter()-started)
        H=sym((1-rho)*S+rho*target(S,method==DIAG,True)-np.eye(d))
        if not admissible(np.linalg.eigvalsh(H),condition_limit):
            return failed(prepared,method,'BCV_FULL_GEOMETRY_FAILURE',cv,time.perf_counter()-started)
        repair=dict(psd_repair_used=False,n_repaired_eigenvalues=0,relative_frobenius_repair=0.,safety_floor=np.nan)
    else:
        if method!=PSD:
            rho=formula_rho(S,prepared['N_eff'],method)
        raw=sym((1-rho)*S+rho*target(S)-np.eye(d))
        H,repair=safety(raw,condition_limit)
    gram=reconstruct(H,prepared,prepared['LD']); eigen=np.linalg.eigvalsh(H); ge=np.linalg.eigvalsh(sym(gram))
    raw_total=np.linalg.eigvalsh(S); raw_latent=raw_total-1
    covariance_seconds=time.perf_counter()-started
    result=coefficients(gram,prepared['Szr'],prepared['p'],prepared['m'])
    row=dict(method=method,N_eff=prepared['N_eff'],status='FINITE',coefficients_finite=bool(np.isfinite(result['theta']).all()),
        raw_total_min_eig=float(raw_total[0]),raw_total_max_eig=float(raw_total[-1]),
        raw_whitened_min_eig=float(raw_latent[0]),raw_whitened_max_eig=float(raw_latent[-1]),
        raw_latent_min_eig=float(raw_latent[0]),raw_latent_max_eig=float(raw_latent[-1]),raw_latent_negative_eig_count=int(np.sum(raw_latent<0)),
        shrinkage_rho=float(rho),shrinkage_rho_formula=float(rho) if method in (OAS,RBLW) else np.nan,
        shrinkage_rho_selected=float(rho),shrinkage_target='NEAREST_PSD' if method==PSD else 'DIAGONAL' if method==DIAG else 'SCALED_IDENTITY',
        post_latent_min_eig=float(eigen[0]),post_latent_max_eig=float(eigen[-1]),post_latent_condition_number=float(eigen[-1]/eigen[0]),
        full_gram_min_eig=float(ge[0]),full_gram_condition_number=float(ge[-1]/ge[0]),
        full_Gram_min_eig=float(ge[0]),full_Gram_condition_number=float(ge[-1]/ge[0]),
        PSD_repair_used=repair['psd_repair_used'],**repair,covariance_runtime=covariance_seconds,
        solve_runtime=result.pop('solve_runtime'),total_estimation_runtime=time.perf_counter()-started,A_projection_used=False)
    if method in (OAS,RBLW):
        label='oas' if method==OAS else 'rblw'
        row.update({label+'_rho_formula':rho,label+'_psd_repair_used':repair['psd_repair_used'],
            label+'_n_repaired_eigenvalues':repair['n_repaired_eigenvalues'],label+'_relative_repair':repair['relative_frobenius_repair']})
    return dict(**result,H_white=H,H=prepared['LD']@H@prepared['LD'].T,gram=gram,
        raw_eigenvalues=raw_latent,post_eigenvalues=eigen,row=row,cv=cv)


def failed(prepared,method,status,cv,runtime):
    m,p=prepared['m'],prepared['p']; nf=prepared['phi'].shape[1]
    return dict(A=np.full((p,m,m),np.nan),Theta_B=np.full((m,nf),np.nan),Theta=np.full((m,nf//4,4),np.nan),
        B=np.full((21,m,nf//4),np.nan),Q=np.full((m,m),np.nan),cv=cv,gram=None,H_white=None,
        row=dict(method=method,status=status,coefficients_finite=False,N_eff=prepared['N_eff'],
            shrinkage_rho=cv['rho'],post_latent_condition_number=np.nan,total_estimation_runtime=runtime))
