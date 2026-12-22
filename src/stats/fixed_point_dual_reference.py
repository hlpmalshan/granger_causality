"""Independent scalar dual-number AD for the tiny smooth reference ONLY.

No production tangent primitives are used. Linear systems are evaluated by
scalar-loop Cholesky and triangular substitution on dual numbers; differentiation
therefore follows elementary arithmetic/sqrt, independently of solve identities.
The full-rank source pinv equals this SPD solve on this qualified tiny fixture.
"""
import numpy as np


class Dual:
    def __init__(self,x,d=0.): self.x,self.d=float(x),float(d)
    def __add__(self,b):
        b=lift(b); return Dual(self.x+b.x,self.d+b.d)
    __radd__=__add__
    def __neg__(self): return Dual(-self.x,-self.d)
    def __sub__(self,b): return self+-lift(b)
    def __rsub__(self,b): return lift(b)+-self
    def __mul__(self,b):
        b=lift(b); return Dual(self.x*b.x,self.d*b.x+self.x*b.d)
    __rmul__=__mul__
    def __truediv__(self,b):
        b=lift(b); return Dual(self.x/b.x,(self.d*b.x-self.x*b.d)/(b.x*b.x))
    def __rtruediv__(self,b): return lift(b)/self
    def sqrt(self):
        s=np.sqrt(self.x); return Dual(s,self.d/(2*s))


def lift(x): return x if isinstance(x,Dual) else Dual(x)


def dual_array(x,d=None):
    x=np.asarray(x); d=np.zeros_like(x) if d is None else np.asarray(d)
    out=np.empty(x.shape,dtype=object)
    for i in np.ndindex(x.shape): out[i]=Dual(x[i],d[i])
    return out


def extract(x,tangent=False):
    x=np.asarray(x); out=np.empty(x.shape)
    for i in np.ndindex(x.shape): out[i]=lift(x[i]).d if tangent else lift(x[i]).x
    return out


def spd_solve(H,b):
    """Tiny scalar Cholesky; no analytic matrix derivative or numpy solve."""
    n=len(H); L=np.zeros((n,n),dtype=object)
    for i in range(n):
        for j in range(i+1):
            z=H[i,j]-sum(L[i,k]*L[j,k] for k in range(j))
            L[i,j]=lift(z).sqrt() if i==j else z/L[j,j]
    vector=np.ndim(b)==1
    b=b[:,None] if vector else b
    z=np.zeros(b.shape,dtype=object); x=np.zeros(b.shape,dtype=object)
    for k in range(b.shape[1]):
        for i in range(n): z[i,k]=(b[i,k]-sum(L[i,j]*z[j,k] for j in range(i)))/L[i,i]
        for i in range(n-1,-1,-1): x[i,k]=(z[i,k]-sum(L[j,i]*x[j,k] for j in range(i+1,n)))/L[i,i]
    return x[:,0] if vector else x


def sym(x): return .5*(x+x.T)


def filter_step(mu,P,F,G,Q,C,R,r,y,first=False):
    mp=(mu if first else F@mu)+G@r
    pp=sym((P if first else F@P@F.T)+Q)
    S=sym(C@pp@C.T+R)
    S=S+np.eye(len(R))*(1e-10*np.trace(S)/len(R))
    K=spd_solve(S,(pp@C.T).T).T
    mf=mp+K@(y-C@mp)
    H=np.eye(len(mu))-K@C
    pf=sym(H@pp@H.T+K@R@K.T)
    return mp,pp,mf,pf


def rts_step(mf,pf,mp,pp,ms,ps,F):
    J=spd_solve(pp,(pf@F.T).T).T
    return mf+J@(ms-mp),sym(pf+J@(ps-pp)@J.T),ps@J.T


def ard(A,cov,c):
    values=[]
    for i in range(c["m"]):
        for j in range(c["m"]):
            if i==j: continue
            idx=np.arange(c["p"])*c["m"]+j
            second=sum(A[i,k]*A[i,k]+cov[i,k,k] for k in idx)
            values.append((c["a0"]+.5*c["p"])/(c["b0"]+.5*second))
    return np.asarray(values,dtype=object)


def shrink(raw,q,c):
    def floor(x): return np.array([z if lift(z).x>1e-10 else Dual(1e-10) for z in x],dtype=object)
    floored=floor(raw); rho=c["Q_shrinkage_rho"]; damp=c["Q_update_damping"]
    candidate=floor((1-rho)*floored+rho*sum(floored)/len(floored))
    return floor((1-damp)*q+damp*candidate)


def reference_sweep(vector,c):
    m,p,nb,nu=(c[k] for k in ("m","p","nb","n_inputs")); n=m*p
    if n>12 or len(c["y"])>30: raise ValueError("Scalar AD is reduced-system only")
    a_end=m*n; b_end=a_end+m*nb*nu; q_end=b_end+m
    A=vector[:a_end].reshape(m,n); B=vector[a_end:b_end].reshape(m,nb*nu); q=vector[b_end:q_end]
    alpha=np.empty((m,m),dtype=object); off=q_end
    for i in range(m):
        for j in range(m):
            if i==j: alpha[i,j]=c["diagonal_prior_precision"]
            else: alpha[i,j]=vector[off]; off+=1
    F=np.vstack((A,np.hstack((np.eye(n-m),np.zeros((n-m,m))))))
    G=np.vstack((B,np.zeros((n-m,nb*nu))))
    Q=np.diag(np.r_[q,np.zeros(n-m)]); C=np.pad(c["C"],((0,0),(0,n-m))); R=c["R"]
    xp=[]; pp=[]; xf=[]; pf=[]; mu=np.zeros(n); P=10*np.eye(n)
    for k,y in enumerate(c["y"]):
        mp,Pp,mu,P=filter_step(mu,P,F,G,Q,C,R,c["regressors"][k],y,k==0)
        xp.append(mp); pp.append(Pp); xf.append(mu); pf.append(P)
    T=len(xf); xs=[None]*T; Ps=[None]*T; lag=[np.zeros((n,n),dtype=object) for _ in range(T)]
    xs[-1]=xf[-1]; Ps[-1]=pf[-1]
    for k in range(T-2,-1,-1): xs[k],Ps[k],lag[k+1]=rts_step(xf[k],pf[k],xp[k+1],pp[k+1],xs[k+1],Ps[k+1],F)
    def stats(current_B):
        zz=np.zeros((n,n),dtype=object); zx=np.zeros((n,m),dtype=object); xx=np.zeros(m,dtype=object)
        for k in range(1,T):
            z=xs[k-1]; x=xs[k][:m]; off=current_B@c["regressors"][k]
            zz=zz+Ps[k-1]+np.outer(z,z)
            zx=zx+lag[k][:m].T+np.outer(z,x)-np.outer(z,off)
            xx=xx+np.diag(Ps[k][:m,:m])+(x-off)*(x-off)
        return sym(zz),zx,xx
    zz,zx,_=stats(B); newA=[]; cov=[]
    for i in range(m):
        H=zz/q[i]+np.diag(np.tile(alpha[i],p))+c["posterior_jitter"]*np.eye(n)
        s=sym(spd_solve(sym(H),np.eye(n)))
        cov.append(s); newA.append(s@(zx[:,i]/q[i]))
    newA=np.stack(newA); cov=np.stack(cov)
    # Inactive stability branch verified independently by the validation driver.
    newalpha=ard(newA,cov,c)
    rr=np.zeros((nb*nu,nb*nu)); rx=np.zeros((nb*nu,m),dtype=object); rz=np.zeros((nb*nu,n),dtype=object)
    for k in range(1,T):
        r=c["regressors"][k]; rr=rr+np.outer(r,r); rx=rx+np.outer(r,xs[k][:m]); rz=rz+np.outer(r,xs[k-1])
    newB=spd_solve(rr,rx-rz@newA.T).T
    zz,zx,xx=stats(newB)
    raw=np.array([(xx[i]-2*(newA[i]@zx[:,i])+newA[i]@zz@newA[i]+np.trace(cov[i]@zz))/(T-1) for i in range(m)],dtype=object)
    newq=shrink(raw,q,c)
    return np.r_[newA.ravel(),newB.ravel(),newq,newalpha],{"A_covariance":cov,"xs":np.stack(xs),"Ps":np.stack(Ps),"lag":np.stack(lag),"raw_Q":raw}


def validate(import_error=None):
    from src.stats.fixed_point_ad_reference import reduced_fixture,errors
    from src.ssm import vb_fixed_point_tangent as prod
    eta,c=reduced_fixture(); rng=np.random.default_rng(360212); blocks=prod.layout(c)["blocks"]
    audit=prod.BranchAudit(); prod.primal_T(eta,c,audit)
    if audit.classification!="SMOOTH_BRANCH_QUALIFIED": raise ValueError("Reference fixture must be smooth")
    rows=[]; primitives=[]
    for name in [*blocks,"mixed"]:
        v=rng.normal(size=len(eta))
        if name!="mixed":
            b=blocks[name]; v[:b["start"]]=0; v[b["stop"]:]=0
        v/=np.linalg.norm(v)
        reference,inter=reference_sweep(dual_array(eta,v),c)
        result,saved=prod.sweep(prod.unpack(eta,c,v),c,capture=True)
        actual=prod.pack(result,c,True); ref=extract(reference,True)
        rel,_=errors(actual,ref)
        comp=max(errors(actual[b["start"]:b["stop"]],ref[b["start"]:b["stop"]])[1] for b in blocks.values())
        pe,_=errors(prod.pack(result,c),extract(reference))
        rows.append({"direction":name,"relative_error":rel,"maximum_block_scaled_component_error":comp,
                     "primal_relative_error":pe,"passed":rel<=1e-7 and comp<=1e-6 and pe<=1e-10})
        if name=="mixed":
            for key,x in saved.items():
                e,em=errors(x.tangent,extract(inter[key],True))
                primitives.append(record(key,e,em))
            for key,b in blocks.items():
                e,em=errors(actual[b["start"]:b["stop"]],ref[b["start"]:b["stop"]])
                primitives.append(record(key+"_update_independent_AD",e,em))
    primitives.extend(primitive_checks(prod,c,rng))
    return {"reference":rows,"primitives":primitives,"backend":"independent scalar dual-number AD / scalar Cholesky",
        "unusable_torch_import":import_error,"dimension":len(eta),"seed_fixture":360211,"seed_directions":360212,
        "branch":audit.classification,"all_passed":all(r["passed"] for r in rows+primitives)}


def record(name,e,em):
    return {"primitive":name,"relative_error":e,"maximum_scaled_error":em,"passed":e<=1e-7 and em<=1e-6}


def primitive_checks(prod,c,rng):
    from src.stats.fixed_point_ad_reference import errors
    P=prod.Pair
    H=rng.normal(size=(4,4)); H=H@H.T+np.eye(4); dH=rng.normal(size=(4,4)); dH=sym(dH)
    b=rng.normal(size=(4,2)); db=rng.normal(size=(4,2))
    sol=prod.solve(P(H,dH),P(b,db)); e,em=errors(H@sol.tangent+dH@sol.value,db)
    rows=[record("linear_solve_tangent_identity",e,em)]
    F=.1*rng.normal(size=(4,4)); dF=rng.normal(size=(4,4)); G=rng.normal(size=(4,2)); dG=rng.normal(size=(4,2))
    C=rng.normal(size=(3,4)); R=.6*np.eye(3); Q=.5*np.eye(4); dQ=np.diag(rng.normal(size=4))
    mu=rng.normal(size=4); dmu=rng.normal(size=4); r=rng.normal(size=2); y=rng.normal(size=3)
    primals=(mu,H,F,G,Q); ds=(dmu,dH,dF,dG,dQ)
    ref=filter_step(*[dual_array(x,d) for x,d in zip(primals,ds)],C,R,r,y)
    out=prod.filter_step(*[P(x,d) for x,d in zip(primals,ds)],C,R,r,y)
    for name,x,z in zip(("pred_mean","pred_covariance","filtered_mean","Joseph_covariance"),out[:4],ref):
        e,em=errors(x.tangent,extract(z,True)); rows.append(record("filter_"+name,e,em))
    inputs=(mu,H,mu+.1,H+np.eye(4),mu-.2,H+.5*np.eye(4),F); ds=(dmu,dH,dmu,dH,dmu,dH,dF)
    refs=rts_step(*[dual_array(x,d) for x,d in zip(inputs,ds)])
    outputs=prod.rts_step(*[P(x,d) for x,d in zip(inputs,ds)])
    for name,x,z in zip(("mean","covariance","lag_moment"),outputs,refs):
        e,em=errors(x.tangent,extract(z,True)); rows.append(record("RTS_"+name,e,em))
    asym=float(np.linalg.norm(outputs[1].tangent-outputs[1].tangent.T)); rows.append(record("symmetric_covariance_product",asym,asym))
    A=rng.normal(size=(2,4)); dA=rng.normal(size=(2,4)); cov=np.stack((H,H)); dcov=np.stack((dH,dH))
    for which in ("mean","covariance"):
        actual=prod.ard_update(P(A,dA),P(cov,dcov),c,which).tangent[~np.eye(2,dtype=bool)]
        ref=ard(dual_array(A,dA if which=="mean" else None),dual_array(cov,dcov if which=="covariance" else None),c)
        e,em=errors(actual,extract(ref,True)); rows.append(record("ARD_"+which+"_contribution",e,em))
    raw=np.array([.5,1.2]); draw=rng.normal(size=2); old=np.array([.8,.6]); dold=rng.normal(size=2)
    actual=prod.shrink_damp(P(raw,draw),P(old,dold),c)
    ref=shrink(dual_array(raw,draw),dual_array(old,dold),c)
    e,em=errors(actual.tangent,extract(ref,True)); rows.append(record("Q_shrinkage_and_damping",e,em))
    return rows
