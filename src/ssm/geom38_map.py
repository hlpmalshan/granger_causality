"""38P canonical physical A/TRF-coefficient/diagonal-Q constrained map.

Full L3 calls the historical E-step and M-step unchanged. Restricted nuisance
maps solve their conditional normal equations; slicing the full-map Jacobian
would incorrectly allow the frozen regression coefficients to compensate.
"""
import copy
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from src.ssm.plik38_likelihood import features,expectation,innovations,B
from src.ssm.plik38_profile import packed,unpack,propose,residual_energy
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius

NAMES=('N0_FIXED','N1_TARGET_A','N2_TARGET_A_PLUS_B','N3_TARGET_A_B_Q','N4_ALL_A','N5_FULL_L3')


class Layout:
    def __init__(self,param,target,source):
        self.p,self.m,_=param['A'].shape;self.target,self.source=target,source
        self.theta_shape=param['Theta'].shape;self.beta_shape=packed(param).shape
        mask=np.ones(self.beta_shape,bool);mask[target,np.arange(self.p)*self.m+source]=False
        self.mask=mask;self.nbeta=int(mask.sum());self.dimension=self.nbeta+self.m
        row,col=np.indices(mask.shape);self.groups={}
        for name,selection in [('target_A',(row==target)&(col<self.p*self.m)),
                               ('other_A',(row!=target)&(col<self.p*self.m)),
                               ('target_B',(row==target)&(col>=self.p*self.m)),
                               ('other_B',(row!=target)&(col>=self.p*self.m))]:
            self.groups[name]=np.r_[selection[mask],np.zeros(self.m,bool)]
        self.groups['Q']=np.r_[np.zeros(self.nbeta,bool),np.ones(self.m,bool)]

    def pack(self,param):return np.r_[packed(param)[self.mask],np.diag(param['Q'])]

    def unpack(self,vector,template):
        beta=packed(template).copy();beta[self.mask]=vector[:self.nbeta]
        return unpack(beta,np.diag(vector[self.nbeta:]),self.p,self.m)

    def tangent(self,vector):
        beta=np.zeros(self.beta_shape);beta[self.mask]=vector[:self.nbeta]
        return unpack(beta,np.diag(vector[self.nbeta:]),self.p,self.m)

    def subset(self,level):
        mask=np.zeros(self.dimension,bool)
        if level>=1:mask|=self.groups['target_A']
        if level>=2:mask|=self.groups['target_B']
        if level>=3:mask[self.nbeta+self.target]=True
        if level>=4:mask|=self.groups['other_A']
        if level>=5:mask[:]=True
        return mask

    def coefficient_mask(self,level):return self.subset(level)[:self.nbeta]

    def scales(self,param):
        scale=np.ones(self.dimension)
        for block,keys,value in [('A',('target_A','other_A'),param['A']),
                                 ('B',('target_B','other_B'),B(param)),('Q',('Q',),np.diag(param['Q']))]:
            mask=np.logical_or.reduce([self.groups[k] for k in keys])
            scale[mask]=1+np.linalg.norm(value)/np.sqrt(mask.sum())
        return scale

    def record(self):
        return dict(dimension=self.dimension,free_A=int((self.groups['target_A']|self.groups['other_A']).sum()),
            TRF_coefficients=int((self.groups['target_B']|self.groups['other_B']).sum()),diagonal_Q=self.m,
            packing='row-major [A lag0 sources, ... A lag p-1 sources, Theta input-major/basis]; fixed tested edge omitted; then diagQ',
            physical_B_note='Theta is the historical nonredundant q20 basis coordinate; physical B=GaussianBasis @ Theta',
            indices={k:np.flatnonzero(v).tolist() for k,v in self.groups.items()})


def conditional_propose(stats,param,layout,level=5):
    if level==5:
        return propose(stats,param,layout.target,layout.source,param['A'][:,layout.target,layout.source],3)
    beta=packed(param).copy();active=np.zeros(beta.shape,bool);active[layout.mask]=layout.coefficient_mask(level)
    G,H=stats['G'],stats['H']
    for i in range(layout.m):
        free=np.flatnonzero(active[i]);fixed=np.flatnonzero(~active[i])
        if len(free):beta[i,free]=cho_solve(cho_factor(G[np.ix_(free,free)],lower=True),H[free,i]-G[np.ix_(free,fixed)]@beta[i,fixed])
    Q=param['Q'].copy();energy=residual_energy(stats,beta)
    for i in np.flatnonzero(layout.subset(level)[layout.nbeta:]):Q[i,i]=max(1e-8,float(energy[i]))
    return unpack(beta,Q,layout.p,layout.m)


def valid(param,layout,fixed):
    finite=all(np.all(np.isfinite(v)) for v in param.values())
    if not finite:return False,dict(reason='NONFINITE',spectral_radius=np.nan)
    radius=float(var_companion_spectral_radius(param['A']))
    error=float(np.max(abs(param['A'][:,layout.target,layout.source]-fixed)))
    okay=radius<.995 and np.all(np.diag(param['Q'])>0) and error<1e-12
    return bool(okay),dict(spectral_radius=radius,tested_edge_constraint_error=error,Q_min=float(np.diag(param['Q']).min()))


def sweep(data,param,layout,level=5,phi=None,guard=None):
    phi=features(data) if phi is None else phi
    stats=expectation(data,param,phi,guard);oldll=stats['observed_loglik']
    candidate=conditional_propose(stats,param,layout,level)
    fixed=param['A'][:,layout.target,layout.source].copy()
    first=float(var_companion_spectral_radius(candidate['A']))
    for power in range(13):
        gamma=2.**-power
        trial={k:param[k]+gamma*(candidate[k]-param[k]) for k in param}
        trial['A'][:,layout.target,layout.source]=fixed
        okay,record=valid(trial,layout,fixed)
        if not okay:continue
        try:ll=innovations(data,trial,phi,guard)
        except (np.linalg.LinAlgError,FloatingPointError):continue
        if ll>=oldll-1e-8*max(1,abs(oldll)):
            return trial,dict(record,observed_loglik=ll,previous_observed_loglik=oldll,gamma=gamma,
                Q_floor_active=bool(np.any(np.diag(candidate['Q'])<=1e-8)),unconstrained_radius=first,
                smooth_branch=gamma==1 and first<.995 and np.all(np.diag(candidate['Q'])>1e-8))
    raise FloatingPointError('No historical safeguarded L3 step accepted')


def stationarity(before,after,layout,oldll,newll):
    x,y=layout.pack(before),layout.pack(after)
    norm=lambda a,b:float(np.linalg.norm(b-a)/(1+np.linalg.norm(a)))
    record=dict(fixed_point_residual=norm(x,y),relative_loglik_change=abs(newll-oldll)/(1+abs(oldll)),
        A_change=norm(before['A'],after['A']),B_change=norm(B(before),B(after)),Q_change=norm(before['Q'],after['Q']))
    record['passed']=record['relative_loglik_change']<1e-8 and max(record[k] for k in ('fixed_point_residual','A_change','B_change','Q_change'))<1e-5
    return record
