"""Exact banded Gaussian trajectory draws for the 41F Gibbs reference."""
import numpy as np
from numba import njit
from scipy.linalg import cholesky_banded, cho_solve_banded
from scipy.linalg.lapack import get_lapack_funcs


@njit(cache=True)
def add_blocks(band, kernel, observed, T, m, p):
    for j in range(T+p-1):
        for delta in range(min(p+1,T+p-1-j)):
            for col in range(m):
                for row in range(col if delta==0 else 0,m):
                    v = 0.
                    for c in range(max(0,j-T+2),min(p-delta,j)+1):
                        v += kernel[(c+delta)*m+row,c*m+col]
                    if j>=p-1 and delta==0:
                        v += observed[row,col]
                    band[delta*m+row-col,j*m+col] = v


class StateDraw:
    """The prehistory is represented once, in chronological source blocks."""
    def __init__(self,y,drive,C,q,R,p):
        self.T,self.m = drive.shape
        self.p,self.q = p,q
        self.drive = drive
        self.measurement_precision = C.T@np.linalg.solve(R,C)
        initial_var = np.r_[np.full((p-1)*self.m,10.),10.+q]
        self.initial_precision = 1/initial_var
        self.linear = np.zeros((len(y)+p-1,self.m))
        self.linear[p-1:] = np.linalg.solve(R,C).T.dot(y.T).T
        self.linear[p-1] += drive[0]/(10+q)
        self.solve_triangular = get_lapack_funcs('tbtrs',dtype=np.float64)

    def factor(self,a):
        T,m,p = self.T,self.m,self.p
        transition = np.column_stack([-a.reshape(m,p,m)[:,::-1,:].reshape(m,p*m),np.eye(m)])
        weighted = transition/self.q[:,None]
        kernel = transition.T@weighted
        band = np.zeros(((p+1)*m,(T+p-1)*m),order='F')
        add_blocks(band,kernel,self.measurement_precision,T,m,p)
        band[0,:p*m] += self.initial_precision
        rhs = self.linear.copy()
        terms = (self.drive[1:]@weighted).reshape(T-1,p+1,m)
        for block in range(p+1):
            rhs[block:block+T-1] += terms[:,block]
        factor = cholesky_banded(band,lower=True,overwrite_ab=True,check_finite=False)
        mean = cho_solve_banded((factor,True),rhs.ravel(),check_finite=False)
        return factor,mean

    def draw(self,a,rng):
        L,mean = self.factor(a)
        noise = rng.standard_normal((len(mean),1))
        deviation,info = self.solve_triangular(L,noise,uplo='L',trans='T',overwrite_b=True)
        if info:
            raise np.linalg.LinAlgError(f'Trajectory triangular solve failed with code {info}')
        return (mean+deviation[:,0]).reshape(-1,self.m)

    def transitions(self,path):
        T,p = self.T,self.p
        design = np.concatenate([path[p-k:p-k+T-1] for k in range(1,p+1)],axis=1)
        return design,path[p:]
