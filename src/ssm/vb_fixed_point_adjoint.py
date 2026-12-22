"""Explicit reverse recursions for the immutable 36EC-A fixed-point map.

One state linearization is reusable across many right-hand sides. Forward
values are obtained from the authoritative 36EC-A routines, with scoped capture
of explicitly named filter/RTS caches. No generic differentiation tape, global
Jacobian, coordinate sweep, or finite difference is used.
"""
from unittest.mock import patch
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from src.ssm import vb_fixed_point_tangent as fp


def sym(x):
    return .5*(x+x.T)


def pack_gradient(A,B,q,alpha,c):
    return fp.pack(tuple(fp.Pair(x) for x in (A,B,q,alpha)),c)


def solve_adjoint(H,x,bar_x):
    """Hx=b: bar_b=H^-T bar_x, bar_H=-bar_b x.T."""
    bar_b=np.linalg.solve(H.T,bar_x)
    return -np.outer(bar_b,x) if x.ndim==1 else -bar_b@x.T,bar_b


def right_solve_adjoint(x,bar_x,factor):
    """X H=L, symmetric positive-definite H; transpose of source solve JVP."""
    bar_left=cho_solve(factor,bar_x.T,check_finite=False).T
    return bar_left,-x.T@bar_left


class LinearizedSweep:
    """Frozen, explicit store/recompute linearization; one scalar VJP at a time."""
    def __init__(self,eta,context):
        self.eta=np.asarray(eta).copy()
        self.context=context
        self.m,self.p=context["m"],context["p"]
        self.n=self.m*self.p
        self.T=len(context["y"])
        self.calls=0
        self.linear_solves=0
        self.forward_recomputations=1
        self._build()
        self.eta.setflags(write=False)

    def _build(self):
        c,m,n,T=self.context,self.m,self.n,self.T
        self.state=fp.unpack(self.eta,c)
        self.A,self.B,self.q,self.alpha=[x.value for x in self.state]
        self.F=np.zeros((n,n)); self.F[:m]=self.A; self.F[m:,:n-m]=np.eye(n-m)
        self.C=np.pad(c["C"],((0,0),(0,n-m)))
        # Capture only named recursion caches, not an operation-level AD tape.
        filtered={k:[] for k in ("xp","Pp","xf","Pf")}
        self.K=np.empty((T,n,len(c["R"])))
        self.J=np.empty((T-1,n,n))
        self.LS=np.empty((T,len(c["R"]),len(c["R"])))
        self.LP=np.empty((T,n,n))
        original_filter,original_pinv=fp.filter_step,fp.right_pinv
        fi,ri=0,T-2
        def capture_pinv(left,H,audit=None,name="pinv"):
            nonlocal fi,ri
            out=original_pinv(left,H,audit,name)
            if name=="filter_innovation_pinv":
                self.K[fi]=out.value
                self.LS[fi]=np.linalg.cholesky(H.value)
                fi+=1
            elif name=="RTS_prediction_pinv":
                self.J[ri]=out.value
                self.LP[ri+1]=np.linalg.cholesky(H.value)
                ri-=1
            return out
        def capture_filter(*args,**kwargs):
            out=original_filter(*args,**kwargs)
            for key,x in zip(filtered,out[:4]): filtered[key].append(x.value)
            return out
        audit=fp.BranchAudit()
        with patch.object(fp,"filter_step",capture_filter),patch.object(fp,"right_pinv",capture_pinv):
            xs,Ps,lag,_=fp.trajectory(self.state,c,audit)
        self.xs,self.Ps=xs.value,Ps.value
        for key,values in filtered.items(): setattr(self,key,np.stack(values))
        del filtered
        zz,zx,_=fp.statistics(xs,Ps,lag,self.state[1],c)
        raw_A,cov=fp.posterior_update(zz,zx,self.state[2],self.state[3],c,audit)
        new_A=fp.stabilize(raw_A,c,audit)
        new_alpha=fp.ard_update(new_A,cov,c)
        new_B=fp.B_update(xs,new_A,c,audit)
        zzQ,zxQ,xxQ=fp.statistics(xs,Ps,lag,new_B,c)
        raw=[]
        for i in range(m):
            a=new_A[i]
            raw.append((xxQ[i]-2.*(a@zxQ[:,i])+a@zzQ@a+fp.trace(cov[i]@zzQ))/max(T-1,1))
        raw=fp.stack(raw)
        new_q=fp.shrink_damp(raw,self.state[2],c,audit)
        if audit.classification=="NONSMOOTH_BRANCH_REQUIRES_REVIEW":
            raise ValueError("36EC-A branch qualification blocks this adjoint")
        self.branch_classification=audit.classification
        self.branch_rows=list(audit.rows.values())
        self.output=fp.pack((new_A,new_B,new_q,new_alpha),c)
        self.raw_A,self.new_A,self.cov=raw_A.value,new_A.value,cov.value
        self.new_B,self.new_alpha,self.raw_Q=new_B.value,new_alpha.value,raw.value
        self.zz,self.zx=zz.value,zx.value
        self.zzQ,self.zxQ=zzQ.value,zxQ.value
        self.row_factors=[]
        for i in range(m):
            prior=np.tile(self.alpha[i],self.p).copy()
            prior[np.arange(self.p)*m+i]=c["diagonal_prior_precision"]
            H=self.zz/self.q[i]+np.diag(prior)+c["posterior_jitter"]*np.eye(n)
            self.row_factors.append(cho_factor(sym(H),lower=True,check_finite=False))
        rdim=c["regressors"].shape[1]
        self.rr=np.zeros((rdim,rdim)); self.rz=np.zeros((rdim,n))
        for t in range(1,T):
            r=c["regressors"][t]
            self.rr+=np.outer(r,r); self.rz+=np.outer(r,self.xs[t-1])
        self.B_factor=cho_factor(self.rr,lower=True,check_finite=False)
        # Lag primal is needed for forward statistics only, then released.
        del lag,xs,Ps
        self.cache_bytes=sum(x.nbytes for x in vars(self).values() if isinstance(x,np.ndarray))

    def _floor_reverse(self,bar,values,bound):
        mask=values>bound
        return bar*mask,float(np.sum(bar[~mask]))

    def _q_reverse(self,bar):
        c=self.context
        rho,damp=c["Q_shrinkage_rho"],c["Q_update_damping"]
        raw=self.raw_Q; positive=np.maximum(raw,1e-10)
        if c["Q_floor_mode"]=="relative_to_mean_diag": bound=c["Q_floor_value"]*positive.mean()
        elif c["Q_floor_mode"]=="absolute": bound=c["Q_floor_value"]
        else: bound=None
        floored=positive if bound is None else np.maximum(positive,bound)
        shrunk=(1-rho)*floored+rho*floored.mean()
        candidate=np.maximum(shrunk,1e-10)
        updated=(1-damp)*self.q+damp*candidate
        bupdated,_=self._floor_reverse(bar,updated,1e-10)
        bold=(1-damp)*bupdated
        bshrunk,_=self._floor_reverse(damp*bupdated,shrunk,1e-10)
        bpositive=(1-rho)*bshrunk+rho*np.mean(bshrunk)
        if bound is not None:
            bpositive,bbound=self._floor_reverse(bpositive,positive,bound)
            if c["Q_floor_mode"]=="relative_to_mean_diag": bpositive+=c["Q_floor_value"]*bbound/self.m
        braw,_=self._floor_reverse(bpositive,raw,1e-10)
        return braw,bold

    def _stats_reverse(self,B,gzz,gzx,gxx,bx,bP):
        """Accumulate all consumers; lag adjoint returned in compact m-by-n form."""
        gzz=sym(gzz)
        barB=np.zeros_like(B)
        for t in range(1,self.T):
            r=self.context["regressors"][t]
            z,x=self.xs[t-1],self.xs[t,:self.m]
            centered=x-B@r
            boffset=-gzx.T@z-2*gxx*centered
            barB+=np.outer(boffset,r)
            if bx is not None:
                bx[t-1]+=2*gzz@z+gzx@centered
                bx[t,:self.m]+=gzx.T@z+2*gxx*centered
                bP[t-1]+=gzz
                bP[t,:self.m,:self.m]+=np.diag(gxx)
        return barB,gzx.T

    def _stability_reverse(self,bar):
        F=self.F.copy(); F[:self.m]=self.raw_A
        eigen,vectors=np.linalg.eig(F)
        k=np.argmax(abs(eigen)); radius=float(abs(eigen[k]))
        if radius<.98: return bar
        order=np.sort(abs(eigen))
        if abs(eigen[k].imag)>=1e-12 or (len(order)>1 and order[-1]-order[-2]<=1e-8):
            raise ValueError("Active stability branch is not qualified by 36EC-A")
        left=np.linalg.solve(vectors.T,np.eye(self.n)[:,k])
        gradient=np.real(np.outer(left,vectors[:,k])*np.conj(eigen[k])/radius)[:self.m]
        scale=.90/(radius+1e-12)
        return scale*bar-.90/(radius+1e-12)**2*np.sum(bar*self.raw_A)*gradient

    def _tail_reverse(self,w,moments=True):
        c,m,n=self.context,self.m,self.n
        bA,bB,bq,ba=[x.value for x in fp.unpack(w,c)]
        ba=ba.copy(); np.fill_diagonal(ba,0.)
        bA=bA.copy(); bB=bB.copy()
        bcov=np.zeros_like(self.cov)
        bx=np.zeros_like(self.xs) if moments else None
        bP=np.zeros_like(self.Ps) if moments else None
        braw,boldq=self._q_reverse(bq)
        gzz=np.zeros((n,n)); gzx=np.zeros((n,m)); gxx=np.zeros(m)
        for i in range(m):
            factor=braw[i]/max(self.T-1,1); a=self.new_A[i]
            gxx[i]+=factor
            gzx[:,i]-=2*factor*a
            bA[i]+=factor*(-2*self.zxQ[:,i]+(self.zzQ+self.zzQ.T)@a)
            gzz+=factor*(np.outer(a,a)+self.cov[i].T)
            bcov[i]+=factor*self.zzQ.T
        bnewB,blag=self._stats_reverse(self.new_B,gzz,gzx,gxx,bx,bP)
        bB+=bnewB
        brhs=cho_solve(self.B_factor,bB.T,check_finite=False)
        bA-=(self.rz.T@brhs).T
        brz=-brhs@self.new_A
        if moments:
            for t in range(1,self.T):
                r=c["regressors"][t]
                bx[t,:m]+=brhs.T@r; bx[t-1]+=brz.T@r
        for i in range(m):
            for j in range(m):
                if i==j: continue
                cols=np.arange(self.p)*m+j
                mean=self.new_A[i,cols]
                rate=c["b0"]+.5*(mean@mean+np.trace(self.cov[i][np.ix_(cols,cols)]))
                brate=-(c["a0"]+.5*self.p)/rate**2*ba[i,j]
                bA[i,cols]+=brate*mean
                bcov[i,cols,cols]+=.5*brate
        bA=self._stability_reverse(bA)
        gzz=np.zeros((n,n)); gzx=np.zeros((n,m)); balpha=np.zeros((m,m))
        for i in range(m):
            h=self.zx[:,i]/self.q[i]
            gCov=sym(bcov[i]+np.outer(bA[i],h))
            bh=self.cov[i].T@bA[i]
            bH=-cho_solve(self.row_factors[i],gCov,check_finite=False)@self.cov[i].T
            gzx[:,i]+=bh/self.q[i]
            boldq[i]-=bh@self.zx[:,i]/self.q[i]**2
            gzz+=bH/self.q[i]
            boldq[i]-=np.sum(bH*self.zz)/self.q[i]**2
            for j in range(m):
                if i!=j: balpha[i,j]+=np.diag(bH)[np.arange(self.p)*m+j].sum()
        boldB,lagA=self._stats_reverse(self.B,gzz,gzx,np.zeros(m),bx,bP)
        self.linear_solves+=m+1
        return boldB,boldq,balpha,bx,bP,blag+lagA

    def vjp_tail_T(self,w):
        """Analytic frozen-moment approximation, solely for linear preconditioning."""
        bB,bq,ba,_,_,_=self._tail_reverse(w,moments=False)
        return pack_gradient(np.zeros_like(self.A),bB,bq,ba,self.context)

    def vjp_T(self,w):
        self.calls+=1
        w=np.asarray(w)
        if w.shape!=self.eta.shape or not np.isfinite(w).all(): raise ValueError("Invalid adjoint direction")
        c,m,n,T=self.context,self.m,self.n,self.T
        bB,bq,ba,bx,bP,blag=self._tail_reverse(w)
        bxp=np.zeros_like(self.xp); bPp=np.zeros_like(self.Pp)
        bF=np.zeros_like(self.F)
        # The forward RTS recursion runs backward in time, so its adjoint runs forward.
        for t in range(T-1):
            J=self.J[t]; D=self.Ps[t+1]-self.Pp[t+1]
            bp=sym(bP[t]); bm=bx[t].copy()
            bJ=2*bp@J@D+np.outer(bm,self.xs[t+1]-self.xp[t+1])
            # Source lag moment = Ps[t+1] J.T, and only its first m rows are used.
            bJ+=blag.T@self.Ps[t+1,:m,:]
            bP[t+1,:m,:]+=blag@J
            next_mean=J.T@bm
            bx[t+1]+=next_mean; bxp[t+1]-=next_mean
            cross=J.T@bp@J
            bP[t+1]+=cross; bPp[t+1]-=cross
            bleft,bpred=right_solve_adjoint(J,bJ,(self.LP[t+1],True))
            bPp[t+1]+=bpred
            bF+=bleft.T@self.Pf[t]
            bP[t]=bp+bleft@self.F
            bx[t]=bm
        # Last smooth state is an identity copy of the last filtered state.
        bG=np.zeros_like(self.B)
        eye=np.eye(n)
        for t in range(T-1,-1,-1):
            bp=sym(bP[t]); bm=bx[t]
            K=self.K[t]; H=eye-K@self.C
            innovation=c["y"][t]-self.C@self.xp[t]
            bK=2*bp@K@c["R"]-2*bp@H@self.Pp[t]@self.C.T+np.outer(bm,innovation)
            bmp=bxp[t]+bm-self.C.T@(K.T@bm)
            bpred=bPp[t]+H.T@bp@H
            bleft,bS=right_solve_adjoint(K,bK,(self.LS[t],True))
            bpred+=bleft@self.C
            bS=sym(bS)
            # Reverse the EXACT trace-dependent innovation jitter, not constant jitter.
            bS+=1e-10*np.trace(bS)/len(c["R"])*np.eye(len(c["R"]))
            bpred=sym(bpred+self.C.T@bS@self.C)
            bG+=np.outer(bmp[:m],c["regressors"][t])
            bq+=np.diag(bpred)[:m]
            if t:
                bF+=np.outer(bmp,self.xf[t-1])+2*bpred@self.F@self.Pf[t-1]
                bx[t-1]+=self.F.T@bmp
                bP[t-1]+=self.F.T@bpred@self.F
        self.linear_solves+=2*T-1
        return pack_gradient(bF[:m],bB+bG,bq,ba,c)

    def vjp_F(self,w):
        return np.asarray(w)-self.vjp_T(w)

    def polynomial_preconditioner(self,w,terms=4):
        """Fixed linear polynomial sum_{k=0}^{terms-1} (DT_frozen-moments.T)^k.

        Unlike a tolerance-stopped inner solve this is a fixed linear operator,
        so standard left-preconditioned GMRES retains its usual interpretation.
        """
        result=np.asarray(w).copy(); term=result.copy()
        for _ in range(terms-1):
            term=self.vjp_tail_T(term); result+=term
        return result


def vjp_T(eta,w,context,linearization=None):
    linearization=LinearizedSweep(eta,context) if linearization is None else linearization
    if not np.array_equal(eta,linearization.eta): raise ValueError("Adjoint linearization state mismatch")
    if context is not linearization.context: raise ValueError("Adjoint linearization context mismatch")
    return linearization.vjp_T(w)


def vjp_F(eta,w,context,linearization=None):
    return np.asarray(w)-vjp_T(eta,w,context,linearization)
