"""Reusable group-sparse priors for Level-1 Hybrid VB VARX A updates.

The interface deliberately exposes prior precision blocks rather than
embedding smoother or nuisance-parameter logic.  A future spike-and-slab
prior can therefore supply unconditional first/second moments without
changing the Kalman, B/Q, Louis, or spectral code.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import copy

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize
from scipy.special import expit


class SparseAPrior(ABC):
    """Interface for off-diagonal lag-group priors."""

    name = "abstract_sparse_A_prior"

    @abstractmethod
    def initialize(self, n_states, n_lags, random_state=None):
        pass

    @abstractmethod
    def update(self, beta_means, row_covariances):
        pass

    @abstractmethod
    def prior_precision_blocks(self):
        """Return an M x M matrix of group precisions (diagonal is NaN)."""

    @abstractmethod
    def posterior_state(self):
        pass

    @abstractmethod
    def edge_score(self, target, source):
        pass

    @abstractmethod
    def diagnostics(self):
        pass

    @abstractmethod
    def state_dict(self):
        pass

    @abstractmethod
    def load_state_dict(self, state):
        """Restore a state produced by state_dict after initialize()."""

    def change_diagnostics(self, previous_state):
        return {}

    def unconditional_A_moments(self, beta_means, row_covariances):
        """Return moments consumed by the nuisance and smoothing updates.

        Continuous Gaussian priors use their q(A) moments unchanged. A future
        spike-and-slab prior can override this hook to return E[beta]=r*m and
        Var(beta)=r*Sigma+r*(1-r)*m*m.T without changing the outer pipeline.
        """
        return (np.asarray(beta_means,float).copy(),
                [np.asarray(value,float).copy() for value in row_covariances])

    def clone(self):
        return copy.deepcopy(self)


class ARDGroupPrior(SparseAPrior):
    """The historical conjugate Gamma group-ARD prior."""

    name = "group_ard"

    def __init__(self, a0=1e-3, b0=1e-3):
        self.a0, self.b0 = float(a0), float(b0)

    def initialize(self, n_states, n_lags, random_state=None):
        self.n_states, self.n_lags = int(n_states), int(n_lags)
        self.shape_ = np.full((n_states, n_states), np.nan)
        self.rate_ = np.full_like(self.shape_, np.nan)
        self.mean_ = np.full_like(self.shape_, self.a0/self.b0)
        np.fill_diagonal(self.mean_, np.nan)
        self.objective_history_ = []; self.state_change_history_ = []
        return self

    def update(self, beta_means, row_covariances):
        old = self.mean_.copy(); total = 0.0
        for target in range(self.n_states):
            for source in range(self.n_states):
                if target == source:
                    continue
                cols = np.asarray([lag*self.n_states+source for lag in range(self.n_lags)])
                mean = beta_means[target, cols]
                cov = row_covariances[target][np.ix_(cols, cols)]
                second = float(mean@mean + np.trace(cov))
                self.shape_[target, source] = self.a0 + .5*self.n_lags
                self.rate_[target, source] = self.b0 + .5*second
                self.mean_[target, source] = self.shape_[target, source]/self.rate_[target, source]
                total += second
        mask = ~np.eye(self.n_states, dtype=bool)
        change = float(np.linalg.norm(self.mean_[mask]-old[mask]) /
                       max(np.linalg.norm(old[mask]), 1e-12))
        self.state_change_history_.append(change); self.objective_history_.append(-total)
        return {"state_change":change,"inner_iterations":1,"objective":-total,"success":True}

    def prior_precision_blocks(self):
        return self.mean_.copy()

    def posterior_state(self):
        return self.mean_[~np.eye(self.n_states, dtype=bool)].copy()

    def edge_score(self, target, source):
        return {"inverse_effective_prior_precision":float(1/self.mean_[target, source]),
                "alpha_mean":float(self.mean_[target, source]),
                "alpha_shape":float(self.shape_[target, source]),
                "alpha_rate":float(self.rate_[target, source])}

    def diagnostics(self):
        values = self.posterior_state()
        return {"prior_name":self.name,"min_effective_prior_precision":float(values.min()),
                "median_effective_prior_precision":float(np.median(values)),
                "max_effective_prior_precision":float(values.max()),
                "precision_dynamic_range":float(values.max()/max(values.min(),1e-300)),
                "scale_state_change":self.state_change_history_[-1] if self.state_change_history_ else np.nan}

    def state_dict(self):
        return {"name":self.name,"a0":self.a0,"b0":self.b0,
                "shape":self.shape_.copy(),"rate":self.rate_.copy(),"mean":self.mean_.copy()}

    def load_state_dict(self,state):
        if state.get("name")!=self.name:raise ValueError("ARD prior state has the wrong type.")
        self.shape_=np.asarray(state["shape"],float).copy();self.rate_=np.asarray(state["rate"],float).copy();self.mean_=np.asarray(state["mean"],float).copy()
        return self


class RegularizedGroupHorseshoePrior(SparseAPrior):
    """Lognormal mean-field VI for a regularized group horseshoe.

    q(log tau) and each q(log lambda_ij) are Gaussian.  The scale ELBO is
    optimized with deterministic Gauss-Hermite quadrature and analytic
    reparameterization gradients.  E[precision] is analytic.
    """

    name = "regularized_group_horseshoe_lognormal_vi"

    def __init__(self, tau0=.03, slab_scale=1.0, quadrature_order=20,
                 inner_max_iter=50, inner_tol=1e-7,
                 initialization="neutral", random_state=None):
        if tau0 <= 0 or slab_scale <= 0:
            raise ValueError("tau0 and slab_scale must be positive.")
        self.tau0, self.slab_scale = float(tau0), float(slab_scale)
        self.quadrature_order = int(quadrature_order)
        self.inner_max_iter, self.inner_tol = int(inner_max_iter), float(inner_tol)
        self.initialization = str(initialization); self.random_state = random_state
        nodes, weights = hermgauss(self.quadrature_order)
        self._gh_nodes = nodes; self._gh_weights = weights/np.sqrt(np.pi)

    def initialize(self, n_states, n_lags, random_state=None):
        self.n_states, self.n_lags = int(n_states), int(n_lags)
        self.groups_ = [(target, source) for target in range(n_states)
                        for source in range(n_states) if target != source]
        self.group_index_ = {pair:index for index,pair in enumerate(self.groups_)}
        shifts = {"conservative":(-.7,-.5),"neutral":(0.,0.),"diffuse":(.7,.5)}
        if self.initialization not in shifts:
            raise ValueError("initialization must be conservative, neutral, or diffuse.")
        tau_shift, local_shift = shifts[self.initialization]
        self.mu_tau_ = np.log(self.tau0)+tau_shift; self.rho_tau_ = np.log(.45)
        self.mu_local_ = np.full(len(self.groups_), local_shift)
        self.rho_local_ = np.full(len(self.groups_), np.log(.55))
        self.objective_history_=[]; self.state_change_history_=[]; self.inner_iterations_history_=[]
        self.optimizer_success_history_=[];self.optimizer_gradient_norm_history_=[];self.optimizer_message_history_=[]; self._refresh_moments()
        return self

    @staticmethod
    def _softplus(value):
        return np.logaddexp(0.0, value)

    def _normal_expectation(self, mu, std, function, derivative=False):
        z = mu + np.sqrt(2.0)*std*self._gh_nodes
        return float(np.sum(self._gh_weights*function(z)))

    def _half_cauchy_log_prior_expectation_and_gradient(self, mu, rho, scale):
        std = np.exp(rho); z = mu+np.sqrt(2.)*std*self._gh_nodes
        centered = z-np.log(scale)
        value = (np.log(2/np.pi)-np.log(scale)+z-self._softplus(2*centered))
        derivative = 1.-2.*expit(2*centered)
        expectation = float(self._gh_weights@value)
        dmu = float(self._gh_weights@derivative)
        drho = float(self._gh_weights@(derivative*(np.sqrt(2.)*std*self._gh_nodes)))
        return expectation, dmu, drho

    def _unpack(self, vector):
        G = len(self.groups_)
        return vector[0], vector[1], vector[2:2+G], vector[2+G:2+2*G]

    def _pack(self):
        return np.r_[self.mu_tau_,self.rho_tau_,self.mu_local_,self.rho_local_]

    def _scale_elbo_and_gradient(self, vector, second_moments):
        mu_t,rho_t,mu_l,rho_l=self._unpack(np.asarray(vector,float)); G=len(mu_l)
        st=np.exp(rho_t); sl=np.exp(rho_l); vt=st*st; vl=sl*sl
        mu_s=mu_t+mu_l; variance=vt+vl; ss=np.sqrt(variance)
        z=mu_s[:,None]+np.sqrt(2.)*ss[:,None]*self._gh_nodes[None,:]
        log_slab_precision=-2*np.log(self.slab_scale)
        log_r=np.logaddexp(-2*z,log_slab_precision)
        dlogr_ds=-2*expit(-2*z-log_slab_precision)
        Elogr=log_r@self._gh_weights
        dE_dmu=dlogr_ds@self._gh_weights
        weighted_node=dlogr_ds@(self._gh_weights*self._gh_nodes)
        dE_drhot=weighted_node*np.sqrt(2.)*vt/ss
        dE_drhol=weighted_node*np.sqrt(2.)*vl/ss
        log_h=-2*mu_s+2*variance
        h=np.exp(np.clip(log_h,-700,700)); Er=h+self.slab_scale**-2
        group=.5*self.n_lags*Elogr-.5*second_moments*Er
        dgroup_mu=.5*self.n_lags*dE_dmu+second_moments*h
        dgroup_rt=.5*self.n_lags*dE_drhot-2*second_moments*h*vt
        dgroup_rl=.5*self.n_lags*dE_drhol-2*second_moments*h*vl

        pt,pmt,prt=self._half_cauchy_log_prior_expectation_and_gradient(mu_t,rho_t,self.tau0)
        local_prior=np.empty(G); local_mu=np.empty(G); local_rho=np.empty(G)
        for index in range(G):
            local_prior[index],local_mu[index],local_rho[index]=self._half_cauchy_log_prior_expectation_and_gradient(mu_l[index],rho_l[index],1.)
        entropy_constant=.5*np.log(2*np.pi*np.e)
        value=float(np.sum(group)+pt+rho_t+entropy_constant+
                    np.sum(local_prior+rho_l+entropy_constant))
        gradient=np.empty_like(vector)
        gradient[0]=np.sum(dgroup_mu)+pmt
        gradient[1]=np.sum(dgroup_rt)+prt+1.
        gradient[2:2+G]=dgroup_mu+local_mu
        gradient[2+G:]=dgroup_rl+local_rho+1.
        if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
            raise FloatingPointError("Non-finite regularized-horseshoe scale ELBO.")
        return value,gradient

    def scale_elbo_and_gradient(self, vector, second_moments):
        """Public hook used by Stage-0 numerical derivative checks."""
        return self._scale_elbo_and_gradient(vector, np.asarray(second_moments,float))

    def _second_moments(self,beta_means,row_covariances):
        values=[]
        for target,source in self.groups_:
            cols=np.asarray([lag*self.n_states+source for lag in range(self.n_lags)])
            mean=beta_means[target,cols];cov=row_covariances[target][np.ix_(cols,cols)]
            values.append(float(mean@mean+np.trace(cov)))
        return np.asarray(values)

    def update(self,beta_means,row_covariances):
        old=self._pack();second=self._second_moments(beta_means,row_covariances)
        bounds=[(-15.,5.),(-6.,1.)]+[(-15.,10.)]*len(self.groups_)+[(-6.,1.)]*len(self.groups_)
        result=minimize(lambda x:-self._scale_elbo_and_gradient(x,second)[0],old,
            jac=lambda x:-self._scale_elbo_and_gradient(x,second)[1],method="L-BFGS-B",
            bounds=bounds,options={"maxiter":self.inner_max_iter,"ftol":self.inner_tol,"gtol":self.inner_tol})
        vector=np.asarray(result.x,float);self.mu_tau_,self.rho_tau_,self.mu_local_,self.rho_local_=self._unpack(vector)
        self._refresh_moments();change=float(np.linalg.norm(vector-old)/max(np.linalg.norm(old),1e-12))
        self.objective_history_.append(float(-result.fun));self.state_change_history_.append(change)
        self.inner_iterations_history_.append(int(result.nit));self.optimizer_success_history_.append(bool(result.success))
        self.optimizer_gradient_norm_history_.append(float(np.linalg.norm(result.jac)))
        self.optimizer_message_history_.append(str(result.message))
        return {"state_change":change,"inner_iterations":int(result.nit),
                "objective":float(-result.fun),"success":bool(result.success),
                "gradient_norm":float(np.linalg.norm(result.jac)),"message":str(result.message)}

    def _refresh_moments(self):
        st=np.exp(self.rho_tau_);sl=np.exp(self.rho_local_);vt=st*st;vl=sl*sl
        self.tau_mean_=float(np.exp(self.mu_tau_+.5*vt));self.tau_second_=float(np.exp(2*self.mu_tau_+2*vt))
        self.lambda_mean_=np.exp(self.mu_local_+.5*vl);self.lambda_second_=np.exp(2*self.mu_local_+2*vl)
        h=np.exp(np.clip(-2*(self.mu_tau_+self.mu_local_)+2*(vt+vl),-700,700))
        precision=h+self.slab_scale**-2
        self.precision_=np.full((self.n_states,self.n_states),np.nan)
        self.effective_variance_=np.full_like(self.precision_,np.nan)
        self.effective_lambda_=np.full_like(self.precision_,np.nan)
        for index,(target,source) in enumerate(self.groups_):
            self.precision_[target,source]=precision[index]
            mu=self.mu_tau_+self.mu_local_[index];std=np.sqrt(vt+vl[index])
            z=mu+np.sqrt(2.)*std*self._gh_nodes
            variance=1./(np.exp(np.clip(-2*z,-700,700))+self.slab_scale**-2)
            self.effective_variance_[target,source]=float(self._gh_weights@variance)
            tau_geo=np.exp(self.mu_tau_);lambda_geo=np.exp(self.mu_local_[index])
            self.effective_lambda_[target,source]=float(np.sqrt(
                self.slab_scale**2*lambda_geo**2/(self.slab_scale**2+tau_geo**2*lambda_geo**2)))

    def prior_precision_blocks(self):
        return self.precision_.copy()

    def posterior_state(self):
        return self._pack().copy()

    def edge_score(self,target,source):
        index=self.group_index_[(target,source)]
        return {"tau_mean":self.tau_mean_,"tau_second_moment":self.tau_second_,
            "tau_log_mean":float(self.mu_tau_),"tau_log_std":float(np.exp(self.rho_tau_)),
            "lambda_mean":float(self.lambda_mean_[index]),"lambda_second_moment":float(self.lambda_second_[index]),
            "lambda_log_mean":float(self.mu_local_[index]),"lambda_log_std":float(np.exp(self.rho_local_[index])),
            "effective_lambda":float(self.effective_lambda_[target,source]),
            "effective_prior_variance":float(self.effective_variance_[target,source]),
            "effective_prior_precision":float(self.precision_[target,source]),
            "inverse_effective_prior_precision":float(1/self.precision_[target,source]),
            "local_escape_score":float(self.lambda_mean_[index])}

    def diagnostics(self):
        values=self.precision_[~np.eye(self.n_states,dtype=bool)]
        lambdas=self.lambda_mean_
        finite=bool(np.all(np.isfinite(self._pack())) and np.all(np.isfinite(values)) and
                    np.all(np.isfinite(self.effective_variance_[~np.eye(self.n_states,dtype=bool)])))
        return {"prior_name":self.name,"tau_mean":self.tau_mean_,"tau_second_moment":self.tau_second_,
            "min_lambda_mean":float(lambdas.min()),"median_lambda_mean":float(np.median(lambdas)),
            "max_lambda_mean":float(lambdas.max()),"min_effective_prior_precision":float(values.min()),
            "median_effective_prior_precision":float(np.median(values)),"max_effective_prior_precision":float(values.max()),
            "precision_dynamic_range":float(values.max()/max(values.min(),1e-300)),
            "scale_state_change":self.state_change_history_[-1] if self.state_change_history_ else np.nan,
            "inner_iterations":self.inner_iterations_history_[-1] if self.inner_iterations_history_ else 0,
            "optimizer_success":self.optimizer_success_history_[-1] if self.optimizer_success_history_ else True,
            "optimizer_gradient_norm":self.optimizer_gradient_norm_history_[-1] if self.optimizer_gradient_norm_history_ else np.nan,
            "optimizer_message":self.optimizer_message_history_[-1] if self.optimizer_message_history_ else "not_run",
            "all_scales_finite":finite}

    def state_dict(self):
        return {"name":self.name,"tau0":self.tau0,"slab_scale":self.slab_scale,
            "mu_tau":self.mu_tau_,"rho_tau":self.rho_tau_,"mu_local":self.mu_local_.copy(),
            "rho_local":self.rho_local_.copy(),"precision":self.precision_.copy(),
            "effective_variance":self.effective_variance_.copy(),
            "objective_history":list(self.objective_history_)}

    def load_state_dict(self,state):
        if state.get("name")!=self.name:raise ValueError("Horseshoe prior state has the wrong type.")
        if not np.isclose(state["tau0"],self.tau0) or not np.isclose(state["slab_scale"],self.slab_scale):
            raise ValueError("Horseshoe prior state hyperparameters do not match.")
        self.mu_tau_=float(state["mu_tau"]);self.rho_tau_=float(state["rho_tau"])
        self.mu_local_=np.asarray(state["mu_local"],float).copy();self.rho_local_=np.asarray(state["rho_local"],float).copy()
        if len(self.mu_local_)!=len(self.groups_) or len(self.rho_local_)!=len(self.groups_):raise ValueError("Horseshoe state group count does not match.")
        self._refresh_moments();return self

    def change_diagnostics(self,previous_state):
        old_mu_t,old_rho_t,old_mu_l,old_rho_l=self._unpack(np.asarray(previous_state,float))
        old_st,new_st=np.exp(old_rho_t),np.exp(self.rho_tau_);old_sl,new_sl=np.exp(old_rho_l),np.exp(self.rho_local_)
        rel=lambda new,old:np.abs(new-old)/np.maximum(np.abs(old),1e-12)
        mu_l=rel(self.mu_local_,old_mu_l);s_l=rel(new_sl,old_sl)
        return {"relative_change_mu_tau":float(rel(self.mu_tau_,old_mu_t)),"relative_change_s_tau":float(rel(new_st,old_st)),
            "median_relative_change_mu_lambda":float(np.median(mu_l)),"max_relative_change_mu_lambda":float(np.max(mu_l)),
            "median_relative_change_s_lambda":float(np.median(s_l)),"max_relative_change_s_lambda":float(np.max(s_l))}


__all__=["SparseAPrior","ARDGroupPrior","RegularizedGroupHorseshoePrior"]
