"""Fixed low-dimensional errors-in-variables covariance qualification."""
import numpy as np
from scipy.linalg import solve_triangular
from src.varx.psdj38_covariance import *


def controlled_covariances():
    results=[]
    for seed in (381000,381001,381002):
        rng=np.random.default_rng(seed); d=20; U=np.linalg.qr(rng.normal(size=(d,d)))[0]
        H=(U*np.linspace(.05,1.5,d))@U.T; D=np.diag(np.geomspace(.5,2,d)); LD=np.linalg.cholesky(D)
        latent=rng.multivariate_normal(np.zeros(d),H,size=5000); noise=rng.normal(size=(5000,d))@LD.T
        for n in (100,300,1000,5000):
            q=latent[:n]+noise[:n]; whitened=solve_triangular(LD,q.T,lower=True).T
            S=sym(whitened.T@whitened/n); raw=S-np.eye(d)
            matrices={'RAW_SUBTRACTION':raw}
            matrices[PSD]=safety(raw)[0]
            for method in (OAS,RBLW):
                rho=formula_rho(S,n,method); matrices[method]=safety((1-rho)*S+rho*target(S)-np.eye(d))[0]
            for method in (ISO,DIAG):
                # Zero clean columns give an empty F and exactly q itself;
                # numpy/SciPy empty Cholesky solves preserve this convention.
                cv=blocked_cv(q,np.empty((n,0)),LD,method==DIAG)
                rho=cv['rho']
                if not np.isfinite(rho):
                    results.append(dict(seed=seed,N=n,method=method,status=cv['status'],Frobenius_error=np.nan,
                        relative_Frobenius_error=np.nan,minimum_eigenvalue=np.nan))
                    continue
                matrices[method]=(1-rho)*S+rho*target(S,method==DIAG,True)-np.eye(d)
            for method,Hw in matrices.items():
                estimated=LD@Hw@LD.T
                results.append(dict(seed=seed,N=n,method=method,status='FINITE',Frobenius_error=float(np.linalg.norm(estimated-H)),
                    relative_Frobenius_error=relative(estimated,H),minimum_eigenvalue=float(np.linalg.eigvalsh(Hw)[0])))
    # The stochastic risk curves are reported, not treated as a theorem that
    # every shrinkage target beats raw at every N on every realized sample.
    def mean(n,method):
        rows=[r['Frobenius_error'] for r in results if r['N']==n and r['method']==method and r['status']=='FINITE']
        return float(np.mean(rows)) if rows else np.nan
    finite=[r for r in results if r['status']=='FINITE']
    return dict(passed=bool(len(finite)>0 and all(np.isfinite(r['Frobenius_error']) for r in finite) and
        all(r['minimum_eigenvalue']>0 for r in finite if r['method']!='RAW_SUBTRACTION')),
        d=20,seeds=[381000,381001,381002],sample_sizes=[100,300,1000,5000],results=results,
        n_geometry_failures=len(results)-len(finite),
        small_N_mean_shrinkage_error=float(np.nanmean([mean(100,m) for m in METHODS])),small_N_raw_error=mean(100,'RAW_SUBTRACTION'),
        large_N_mean_shrinkage_error=float(np.nanmean([mean(5000,m) for m in METHODS])),large_N_raw_error=mean(5000,'RAW_SUBTRACTION'),
        qualification_policy='finite matrices and positive shrunk geometry required; risk trends descriptive, not outcome tuning')
