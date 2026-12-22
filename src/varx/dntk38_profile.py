"""Exact nuisance Schur profiling and single standardization of recurrent edges."""
import time
import numpy as np
from scipy.linalg import cho_factor,cho_solve


def relative(a,b):
    return float(np.linalg.norm(a-b)/max(np.finfo(float).tiny,np.linalg.norm(b)))


def profile(G,h,target,p,m):
    started=time.perf_counter(); self_columns=np.arange(p)*m+target
    cross=np.array([k*m+j for k in range(p) for j in range(m) if j!=target])
    nuisance=np.r_[self_columns,np.arange(p*m,len(G))]
    Gnn=G[np.ix_(nuisance,nuisance)]; Gcn=G[np.ix_(cross,nuisance)]; Gcc=G[np.ix_(cross,cross)]
    factor=cho_factor(Gnn,lower=True); nn_cross=cho_solve(factor,Gcn.T); nn_h=cho_solve(factor,h[nuisance])
    barG=Gcc-Gcn@nn_cross; barG=.5*(barG+barG.T); barh=h[cross]-Gcn@nn_h
    scales=np.sqrt(np.maximum(np.diag(barG),1e-12)); Gs=barG/np.outer(scales,scales); Gs=.5*(Gs+Gs.T); hs=barh/scales
    sources=np.array([j for j in range(m) if j!=target]); groups=[np.arange(p)*(m-1)+j for j in range(m-1)]
    theta=cho_solve(cho_factor(Gs,lower=True),hs); c=theta/scales
    packed=np.zeros(len(G)); packed[cross]=c; packed[nuisance]=cho_solve(factor,h[nuisance]-Gcn.T@c)
    direct=cho_solve(cho_factor(G,lower=True),h); eigen=np.linalg.eigvalsh(Gs); raw=np.linalg.eigvalsh(barG)
    row=dict(target=target,profiled_G_min_eig=float(raw[0]),profiled_G_max_eig=float(raw[-1]),
        profiled_G_condition=float(raw[-1]/raw[0]),standardized_G_min_eig=float(eigen[0]),standardized_G_max_eig=float(eigen[-1]),
        standardized_G_condition=float(eigen[-1]/eigen[0]),standardization_floor_count=int(np.sum(np.diag(barG)<1e-12)),
        standardized_G_eigenvalues=eigen.tolist(),profiled_G_eigenvalues=raw.tolist(),
        nuisance_G_condition=float(np.linalg.cond(Gnn)),nuisance_machine_ridge=0.,
        nuisance_profile_replay_error=relative(packed,direct),profiling_runtime=time.perf_counter()-started)
    return dict(Gs=Gs,hs=hs,barG=barG,barh=barh,scales=scales,cross_columns=cross,nuisance_columns=nuisance,
        Gnn=Gnn,Gnc=Gcn.T,hn=h[nuisance],sources=sources,groups=groups,row=row,p=p,m=m)


def unpack(problem,theta):
    c=np.asarray(theta)/problem['scales']; n=cho_solve(cho_factor(problem['Gnn'],lower=True),problem['hn']-problem['Gnc']@c)
    packed=np.zeros(len(c)+len(n)); packed[problem['cross_columns']]=c; packed[problem['nuisance_columns']]=n
    return packed


def standardized_reference(problem,A,target):
    packed=np.hstack(A)[target]
    return problem['scales']*packed[problem['cross_columns']]
