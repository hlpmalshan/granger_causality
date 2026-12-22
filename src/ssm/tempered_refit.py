"""37G changes only edge lag kernels, including their conjugate alpha/ELBO terms."""
import time
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.special import digamma,gammaln
from src.ssm.multiscore_refit import MultiscoreGPRefit,make_model as previous_model
from src.ssm.tempered_kernels import definition
from src.ssm.hybrid_gp_refit import array_hash


class TemperedGPRefit(MultiscoreGPRefit):
    def __init__(self,*args,support,kernel_definition,**kwargs):
        core=np.asarray(kernel_definition["core_kernel"])
        rescue=np.asarray(kernel_definition["rescue_kernel"])
        super().__init__(*args,support=support,kernel=core,**kwargs)
        self.kernel_definition_=kernel_definition
        self.kernel_method_=kernel_definition["method_id"]
        self.provenance_=np.array(support["provenance"],copy=True)
        self.provenance_.setflags(write=False)
        self.provenance_hash_=array_hash(self.provenance_)
        if self.provenance_hash_!=support["provenance_SHA256"]:
            raise ValueError("Support provenance hash mismatch")
        self.provenance_aware_=kernel_definition["architecture"]=="provenance_aware"
        factor=cho_factor(rescue,lower=True)
        self.rescue_precision_=cho_solve(factor,np.eye(self.na))
        self.rescue_logdet_=float(2*np.log(np.diag(factor[0])).sum())

    def __setstate__(self,state):
        super().__setstate__(state)
        self.provenance_.setflags(write=False)

    def _edge_prior(self,target,source):
        return ((self.rescue_precision_,self.rescue_logdet_) if self.provenance_[target,source]==3
                else (self.kernel_precision,self.kernel_logdet))

    def _update_q_A(self,stats):
        if not self.provenance_aware_:
            return super()._update_q_A(stats)
        started=time.perf_counter()
        m,d=self.n_states,self.n_states*self.na
        self._beta_means_=np.zeros((m,d))
        self.A_row_covariances_=[]
        for target,sources in enumerate(self.active_sources):
            cols=self._columns(target)
            precision=stats["S_zz"][np.ix_(cols,cols)].copy()/self.Q[target,target]
            for source in sources:
                index=np.searchsorted(cols,self._source_columns(source))
                prior=(self.diagonal_prior_precision*np.eye(self.na) if source==target else
                       self.alpha_mean_[target,source]*self._edge_prior(target,source)[0])
                precision[np.ix_(index,index)]+=prior
            precision.flat[::len(cols)+1]+=self.posterior_jitter
            try:
                factor=cho_factor((precision+precision.T)/2,lower=True)
            except np.linalg.LinAlgError:
                self.cholesky_failures_+=1
                raise
            self._beta_means_[target,cols]=cho_solve(factor,stats["S_zx"][cols,target]/self.Q[target,target])
            small=cho_solve(factor,np.eye(len(cols)))
            full=np.zeros((d,d))
            full[np.ix_(cols,cols)]=(small+small.T)/2
            self.A_row_covariances_.append(full)
        self.A_mean_matrices_=self._unpack_A(self._beta_means_)
        self._add_time("A_row_update_seconds",time.perf_counter()-started)

    def _update_q_alpha(self):
        if not self.provenance_aware_:
            return super()._update_q_alpha()
        started=time.perf_counter()
        shape=np.full((self.n_states,self.n_states),np.nan)
        rate=shape.copy()
        for target,sources in enumerate(self.active_sources):
            for source in sources:
                if source==target:
                    continue
                cols=self._source_columns(source)
                mean=self._beta_means_[target,cols]
                cov=self.A_row_covariances_[target][np.ix_(cols,cols)]
                precision=self._edge_prior(target,source)[0]
                shape[target,source]=self.a0+self.na/2
                rate[target,source]=self.b0+.5*(mean@precision@mean+np.sum(precision*cov.T))
        self.alpha_shape_,self.alpha_rate_,self.alpha_mean_=shape,rate,shape/rate
        self._add_time("alpha_update_seconds",time.perf_counter()-started)

    def regression_elbo(self,stats):
        if not self.provenance_aware_:
            return super().regression_elbo(stats)
        total=0.
        for target,sources in enumerate(self.active_sources):
            cols=self._columns(target)
            mean=self._beta_means_[target,cols]
            cov=self.A_row_covariances_[target][np.ix_(cols,cols)]
            gram=stats["S_zz"][np.ix_(cols,cols)]
            sse=stats["S_xx"][target]-2*mean@stats["S_zx"][cols,target]+mean@gram@mean+np.sum(gram*cov.T)
            q=self.Q[target,target]
            total-=.5*(stats["n_transitions"]*np.log(2*np.pi*q)+sse/q)
            sign,logdet=np.linalg.slogdet(cov)
            if sign<=0:
                raise FloatingPointError("Non-PD selected row posterior")
            total+=.5*(len(cols)*(1+np.log(2*np.pi))+logdet)
            for source in sources:
                index=np.searchsorted(cols,self._source_columns(source))
                mu,group=mean[index],cov[np.ix_(index,index)]
                if source==target:
                    precision=self.diagonal_prior_precision
                    total+=.5*self.na*np.log(precision/(2*np.pi))-.5*precision*(mu@mu+np.trace(group))
                    continue
                precision,logdet=self._edge_prior(target,source)
                a,b=self.alpha_shape_[target,source],self.alpha_rate_[target,source]
                ea,elog=a/b,digamma(a)-np.log(b)
                second=mu@precision@mu+np.sum(precision*group.T)
                total+=.5*(self.na*elog-self.na*np.log(2*np.pi)-logdet-ea*second)
                total+=self.a0*np.log(self.b0)-gammaln(self.a0)+(self.a0-1)*elog-self.b0*ea
                total+=a-np.log(b)+gammaln(a)+(1-a)*digamma(a)
        return float(total)


def make_model(data,method,config,support=None,coarse_sources=None):
    if method=="IND-DENSE":
        return previous_model(data,method,config)
    spec=definition(method)
    if support is None:
        raise ValueError("37G requires frozen 37F support")
    return TemperedGPRefit(na=5,nb=3,C=data["C"],B_matrices=data["B"],Q=data["Q"],R=data["R"],support=support,
        kernel_definition=spec,max_iter=config["maximum_iterations"],tol_A_change=1e-4,tol_alpha_change=1e-4,
        tol_objective=1e-4,a0=.001,b0=.001,diagonal_prior_precision=1e-4,posterior_jitter=1e-8)
