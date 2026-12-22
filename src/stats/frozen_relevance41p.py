"""Additive conditional A information from immutable local posterior moments."""
from collections import deque
from time import perf_counter
from unittest.mock import patch

import numpy as np

from src.stats import weighted_relevance41o as o

KEYS=('S_XX','S_Xx','S_XU')
PRIOR=np.tile(o.j.uniform(20,600),(1,5))


def extract(trial,param,diagnostic=False):
    began=perf_counter()
    obs=trial['observed']
    b=param['Theta'].reshape(20,-1)
    q=np.diag(param['Q'])
    mean_only=[]
    original=o.vb.posterior_moments
    def capture(raw,phi,nb,m):
        if not mean_only:
            means=raw['smoother']['x_smooth']
            inputs=phi[1:]
            mean_only.append(dict(S_XX=means[:-1].T@means[:-1],
                                  S_Xx=means[:-1].T@means[1:,:m],S_XU=means[:-1].T@inputs,
                                  N_eff=len(inputs)))
        return original(raw,phi,nb,m)
    with patch.object(o.vb,'posterior_moments',capture if diagnostic else original):
        post=o.vb.smooth(obs['y'],trial['phi'],b,np.hstack(param['A']),q,obs['C'],obs['R'],
                         guard=o.g.A.resource_guard)
    stats={key:post['stats'][key] for key in (*KEYS,'N_eff')}
    assert stats['N_eff']==len(obs['y'])-1
    return dict(stats=stats,mean_only=mean_only[0] if mean_only else None,seconds=perf_counter()-began)


def combine(left,right,a=1.,b=1.):
    return {key:a*left[key]+b*right[key] for key in (*KEYS,'N_eff')}


class Memory:
    def __init__(self):
        self.recent=deque(maxlen=5)
        self.fixed=None
        self.ewma={}
        self.count=0

    def push(self,info):
        self.count+=1
        if self.count<=5:
            self.fixed=info if self.fixed is None else combine(self.fixed,info)
            if self.count==5:
                self.ewma={50:self.fixed,80:self.fixed}
            out={}
        else:
            rolling=self.recent[0]
            for entry in list(self.recent)[1:]:
                rolling=combine(rolling,entry)
            self.ewma={i:combine(old,info,i/100,5*(1-i/100)) for i,old in self.ewma.items()}
            out={'FROZEN-FIXED-K5':self.fixed,'FROZEN-ROLLING-K5':rolling,
                 **{f'FROZEN-EWMA-{i:03d}':data for i,data in self.ewma.items()}}
        self.recent.append(info)
        return out

    def nbytes(self):
        unique={id(x):x for x in [self.fixed,*self.recent,*self.ewma.values()] if x is not None}
        return sum(x[key].nbytes for x in unique.values() for key in KEYS)


def solve(stats,param):
    b=param['Theta'].reshape(20,-1)
    q=np.diag(param['Q'])
    return o.vb.update(dict(stats=stats),b,q,PRIOR)


def relevance(mean):
    return o.m.rank(np.linalg.norm(o.j.groups(mean),axis=-1)[o.OFF])
