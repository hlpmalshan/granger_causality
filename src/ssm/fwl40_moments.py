"""Profile the TRF block using complete posterior sufficient statistics."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve

class InvalidSchur(ValueError):
    category='FWL_SCHUR_COMPLEMENT_INVALID'

def spectral(matrix,tolerance):
    values,vectors=np.linalg.eigh((matrix+matrix.T)*.5)
    floor=tolerance*max(float(np.max(np.abs(values))),np.finfo(float).tiny)
    return values,vectors,values>floor,floor

def profile(moments,tolerance=1e-12):
    zz=moments['S_XX']
    zp=moments['S_XU']
    pp=moments['S_UU']
    values,U,keep,floor=spectral(pp,tolerance)
    if values[0]<-floor:
        raise InvalidSchur('TRF Gram is indefinite')
    rhs=np.column_stack((zp.T,moments['S_Ux']))
    if keep.all():
        solution=cho_solve(cho_factor((pp+pp.T)*.5,lower=True),rhs)
    else:
        V=U[:,keep]
        solution=V@((V.T@rhs)/values[keep,None])
    k,ky=np.split(solution,[zz.shape[0]],axis=1)
    residual=zz-zp@k
    residual=(residual+residual.T)*.5
    eigen,V=np.linalg.eigh(residual)
    negative_limit=tolerance*max(float(np.linalg.norm(zz,2)),np.finfo(float).tiny)
    if eigen[0]<-negative_limit:
        raise InvalidSchur(f'Schur eigenvalue {eigen[0]:g} below {-negative_limit:g}')
    if eigen[0]<0:
        residual=(V*np.maximum(eigen,0.))@V.T
        residual=(residual+residual.T)*.5
    orth=float(np.linalg.norm(zp-k.T@pp)/(1+np.linalg.norm(zp)))
    if orth>=1e-10:
        raise InvalidSchur(f'Residual cross-block magnitude {orth:g}')
    return dict(gram=residual,cross=moments['S_Xx']-zp@ky,k=k,ky=ky,
        orthogonality=orth,raw_min_eigenvalue=float(eigen[0]),psi_rank=int(keep.sum()))

def theta_at(A,profiled):
    return profiled['ky'].T-A@profiled['k'].T

def geometry(moments,profiled,tolerance=1e-12):
    def diag(matrix):
        vals,U,keep,_=spectral(matrix,tolerance)
        positive=vals[keep]
        weights=positive/positive.sum() if len(positive) else positive
        rank=float(np.exp(-np.sum(weights*np.log(weights)))) if len(weights) else 0.
        condition=float(vals[-1]/vals[0]) if keep.all() else float('inf')
        return U[:,keep]/np.sqrt(positive),rank,condition
    wz,rank,czz=diag(moments['S_XX'])
    wp,_,cpp=diag(moments['S_UU'])
    _,rperp,cperp=diag(profiled['gram'])
    canonical=np.linalg.svd(wz.T@moments['S_XU']@wp,compute_uv=False)
    return dict(rho_canonical=float(canonical[0]) if len(canonical) else 0.,canonical_singular_values=canonical.tolist(),
        R_excitation=float(np.trace(profiled['gram'])/np.trace(moments['S_XX'])),
        condition_number_Szz=czz,condition_number_Spsi=cpp,condition_number_Szz_perp=cperp,
        minimum_eigenvalue_Szz_perp=profiled['raw_min_eigenvalue'],effective_rank_Szz=rank,effective_rank_Szz_perp=rperp,
        orthogonality_residual=profiled['orthogonality'],psi_rank=profiled['psi_rank'])
