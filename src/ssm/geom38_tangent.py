"""Analytic forward tangent of the current q20 constrained L3 map.

The 36EC linear-solve differential dX=solve(H,dR-dH X) is reused, but the
filter, structured RTS, joint q20 regression and conditional-Q derivative
are derived for this map. Cached primal buffers have no parameter axis.
Only one directional tangent is stored. No dense parameter Jacobian exists.
"""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from src.ssm.restart38_kalman import drive_smoother
from src.ssm.plik38_likelihood import features
from src.ssm.trfb38_basis import trf_drive
from src.ssm.bq38_moments import posterior_moments
from src.ssm.trfb38_joint_mstep import joint_statistics
from src.ssm.plik38_profile import packed,unpack
from src.ssm.geom38_map import conditional_propose
from src.ssm.kalman_varx_p import _safe_logdet_spd


class BranchFailure(ValueError):pass


def sym(a):return .5*(a+a.T)


class Tangent:
    def __init__(self,data,param,layout,guard=None):
        self.data,self.param,self.layout,self.guard=data,param,layout,guard
        self.phi=features(data);self.A=np.hstack(param['A']);m=layout.m;d=m*layout.p
        raw=drive_smoother(data['y'],trf_drive(param['Theta'],self.phi),param['A'],data['C'],param['Q'],data['R'],full=True,guard=guard)
        if raw['runtime_fallback']:raise BranchFailure('Historical smoother fallback: tangent unqualified')
        self.raw=raw;self.f=raw['filter'];self.s=raw['smoother'];T=len(data['y'])
        moments=posterior_moments(raw,self.phi,1,m);G,H=joint_statistics(moments);N=moments['N_eff']
        self.stats=dict(G=G/N,H=H/N,s=np.diag(moments['S_xx'])/N,N=N,observed_loglik=raw['log_likelihood'])
        self.filter_cache=[];self.rts_cache=[]
        for t in range(T):
            if guard and t%25==0:guard()
            P=self.f['P_pred'][t];C=data['C'];rawS=C@P[:m,:m]@C.T+data['R'];S,_=_safe_logdet_spd(rawS)
            expected=sym(rawS)+1e-10*np.trace(sym(rawS))/len(C)*np.eye(len(C))
            if not np.allclose(S,expected,rtol=0,atol=1e-14):raise BranchFailure('Innovation jitter branch changed')
            factor=cho_factor(S,lower=True);L=P[:,:m]@C.T;K=cho_solve(factor,L.T).T
            self.filter_cache.append((factor,L,K,S-rawS))
            if t<T-1:
                cross=np.empty((d,d));cross[:,:m]=self.f['P_filt'][t]@self.A.T;cross[:,m:]=self.f['P_filt'][t,:,:d-m]
                pfactor=cho_factor(self.f['P_pred'][t+1],lower=True)
                self.rts_cache.append((pfactor,cho_solve(pfactor,cross.T).T))

    def moments_jvp(self,v):
        layout=self.layout;m,d=layout.m,layout.m*layout.p;data=self.data;T=len(data['y']);C=data['C']
        delta=layout.tangent(v);dA=np.hstack(delta['A']);dg=trf_drive(delta['Theta'],self.phi)
        dmp=np.zeros((T,d));dpp=np.zeros((T,d,d));dmf=np.zeros((T,d));dpf=np.zeros((T,d,d))
        previous_mean=np.zeros(d);previous_cov=np.zeros((d,d))
        for t in range(T):
            if self.guard and t%25==0:self.guard()
            if t==0:
                mean=previous_mean.copy();mean[:m]+=dg[t];cov=previous_cov.copy();cov[:m,:m]+=delta['Q']
            else:
                mean=np.empty(d);mean[:m]=dA@self.f['x_filt'][t-1]+self.A@previous_mean+dg[t];mean[m:]=previous_mean[:-m]
                P=self.f['P_filt'][t-1];top=dA@P+self.A@previous_cov;cov=np.empty((d,d))
                cov[:m,:m]=top@self.A.T+(self.A@P)@dA.T+delta['Q']
                cov[:m,m:]=top[:,:d-m];cov[m:,:m]=cov[:m,m:].T;cov[m:,m:]=previous_cov[:d-m,:d-m]
            cov=sym(cov);factor,L,K,jitter=self.filter_cache[t]
            rawdS=C@cov[:m,:m]@C.T;djitter=1e-10*np.trace(rawdS)/len(C)*np.eye(len(C));dS=rawdS+djitter
            dL=cov[:,:m]@C.T;dK=cho_solve(factor,(dL-K@dS).T).T
            innovation=data['y'][t]-C@self.f['x_pred'][t,:m]
            filtered=mean+dK@innovation-K@C@mean[:m]
            covariance=sym(cov-dK@L.T-K@dL.T-dK@jitter@K.T-K@djitter@K.T-K@jitter@dK.T)
            dmp[t],dpp[t],dmf[t],dpf[t]=mean,cov,filtered,covariance
            previous_mean,previous_cov=filtered,covariance
        dms=dmf.copy();dps=dpf  # backward overwrite, matching the production memory pattern
        dim=d+self.phi.shape[1];dG=np.zeros((dim,dim));dH=np.zeros((dim,m));ds=np.zeros(m)
        def accumulate(t,lag):
            z,x=self.s['x_smooth'][t-1],self.s['x_smooth'][t,:m];dz,dx=dms[t-1],dms[t,:m];u=self.phi[t]
            dG[:d,:d]+=dps[t-1]+np.outer(dz,z)+np.outer(z,dz)
            dG[:d,d:]+=np.outer(dz,u)
            dH[:d]+=lag.T+np.outer(dz,x)+np.outer(z,dx)
            dH[d:]+=np.outer(u,dx);ds[:]+=np.diag(dps[t,:m,:m])+2*x*dx
        for t in range(T-2,-1,-1):
            if self.guard and t%25==0:self.guard()
            factor,J=self.rts_cache[t];cross=np.empty((d,d))
            cross[:,:m]=dpf[t]@self.A.T+self.f['P_filt'][t]@dA.T;cross[:,m:]=dpf[t,:,:d-m]
            dJ=cho_solve(factor,(cross-J@dpp[t+1]).T).T
            lag=(dps[t+1]@J.T+self.s['P_smooth'][t+1]@dJ.T)[:m]
            dms[t]=dmf[t]+dJ@(self.s['x_smooth'][t+1]-self.f['x_pred'][t+1])+J@(dms[t+1]-dmp[t+1])
            diff=self.s['P_smooth'][t+1]-self.f['P_pred'][t+1]
            dps[t]=sym(dpf[t]+dJ@diff@J.T+J@(dps[t+1]-dpp[t+1])@J.T+J@diff@dJ.T)
            accumulate(t+1,lag)
        dG[d:,:d]=dG[:d,d:].T
        return dict(G=sym(dG)/(T-1),H=dH/(T-1),s=ds/(T-1))

    def jvp(self,v,level=5):
        if np.iscomplexobj(v):return self.jvp(v.real,level)+1j*self.jvp(v.imag,level)
        if not np.any(v):return np.zeros_like(v)
        layout=self.layout;stats=self.stats;d=self.moments_jvp(v)
        updated=conditional_propose(stats,self.param,layout,level)
        if np.any(np.diag(updated['Q'])<=1e-8):raise BranchFailure('Active Q floor')
        beta=packed(updated);dbeta=packed(layout.tangent(v));active=np.zeros(beta.shape,bool)
        active[layout.mask]=layout.coefficient_mask(level)
        G=stats['G']
        for i in range(layout.m):
            free=np.flatnonzero(active[i]);fixed=np.flatnonzero(~active[i])
            if len(free):
                rhs=d['H'][free,i]-d['G'][free]@beta[i]-G[np.ix_(free,fixed)]@dbeta[i,fixed]
                dbeta[i,free]=cho_solve(cho_factor(G[np.ix_(free,free)],lower=True),rhs)
        dq=np.asarray(v[layout.nbeta:]).copy()
        energy=d['s']-2*np.sum(dbeta*stats['H'].T+beta*d['H'].T,axis=1)
        energy+=2*np.sum((beta@G)*dbeta,axis=1)+np.sum((beta@d['G'])*beta,axis=1)
        qmask=layout.subset(level)[layout.nbeta:];dq[qmask]=energy[qmask]
        return np.r_[dbeta[layout.mask],dq]
