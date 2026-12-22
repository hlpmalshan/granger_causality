"""Independent tiny-system PyTorch reference, never used on production states.

This module implements the entire primal independently in tensor operations;
torch.func.jvp supplies derivatives. It does not call the production sweep/JVP.
"""
import numpy as np


def tensor_backend():
    import torch
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    return torch


def reference_sweep(vector, c):
    import torch as t
    m,p,nb,nu = (c[k] for k in ("m","p","nb","n_inputs"))
    n = m*p
    if n>12 or len(c["y"])>30: raise ValueError("AD reference is reduced-system only")
    a_end = m*n; b_end=a_end+m*nb*nu; q_end=b_end+m
    A = vector[:a_end].reshape(m,n)
    B = vector[a_end:b_end].reshape(m,nb*nu)
    q = vector[b_end:q_end]
    # Index mapping is independent of the production pack/unpack implementation.
    alpha_rows=[]; offset=q_end
    for i in range(m):
        vals=[]
        for j in range(m):
            if i==j: vals.append(vector.new_tensor(c["diagonal_prior_precision"]))
            else: vals.append(vector[offset]); offset+=1
        alpha_rows.append(t.stack(vals))
    alpha=t.stack(alpha_rows)
    F=t.cat((A,t.cat((t.eye(n-m),t.zeros((n-m,m))),dim=1)),dim=0)
    G=t.cat((B,t.zeros((n-m,nb*nu))),dim=0)
    Q=t.diag(t.cat((q,t.zeros(n-m))))
    C=t.cat((t.as_tensor(c["C"]),t.zeros((len(c["C"]),n-m))),dim=1)
    R=t.as_tensor(c["R"]); y=t.as_tensor(c["y"]); regressors=t.as_tensor(c["regressors"])
    def sym(x): return .5*(x+x.T)
    xp=[]; Pp=[]; xf=[]; Pf=[]
    prev=t.zeros(n); covariance=10*t.eye(n)
    for k in range(len(y)):
        mp=(prev if k==0 else F@prev)+G@regressors[k]
        pp=sym((covariance if k==0 else F@covariance@F.T)+Q)
        innov=y[k]-C@mp
        S=sym(C@pp@C.T+R)
        S=S+1e-10*t.trace(S)/len(R)*t.eye(len(R))
        K=pp@C.T@t.linalg.pinv(S,rtol=1e-15)
        prev=mp+K@innov
        H=t.eye(n)-K@C
        covariance=sym(H@pp@H.T+K@R@K.T)
        xp.append(mp); Pp.append(pp); xf.append(prev); Pf.append(covariance)
    xs=[None]*len(y); Ps=[None]*len(y); lag=[t.zeros((n,n)) for _ in y]
    xs[-1]=xf[-1]; Ps[-1]=Pf[-1]
    for k in range(len(y)-2,-1,-1):
        J=Pf[k]@F.T@t.linalg.pinv(Pp[k+1],rtol=1e-15)
        xs[k]=xf[k]+J@(xs[k+1]-xp[k+1])
        Ps[k]=sym(Pf[k]+J@(Ps[k+1]-Pp[k+1])@J.T)
        lag[k+1]=Ps[k+1]@J.T
    def stats(current_B):
        zz=t.zeros((n,n)); zx=t.zeros((n,m)); xx=t.zeros(m)
        for k in range(1,len(y)):
            z=xs[k-1]; x=xs[k][:m]; offset=current_B@regressors[k]
            zz=zz+Ps[k-1]+t.outer(z,z)
            zx=zx+lag[k][:m].T+t.outer(z,x)-t.outer(z,offset)
            xx=xx+t.diag(Ps[k][:m,:m])+(x-offset)**2
        return sym(zz),zx,xx
    zz,zx,_=stats(B)
    new_A=[]; covs=[]
    for i in range(m):
        H=zz/q[i]+t.diag(alpha[i].repeat(p))+c["posterior_jitter"]*t.eye(n)
        L=t.linalg.cholesky(sym(H))
        cov=sym(t.linalg.solve(L.T,t.linalg.solve(L,t.eye(n))))
        new_A.append(cov@(zx[:,i]/q[i])); covs.append(cov)
    new_A=t.stack(new_A); covs=t.stack(covs)
    # The tiny reference fixture is frozen on the inactive stability branch.
    alpha_new=[]
    for i in range(m):
        for j in range(m):
            if i==j: continue
            idx=t.arange(p)*m+j
            moment=(new_A[i,idx]**2).sum()+t.diag(covs[i])[idx].sum()
            alpha_new.append((c["a0"]+.5*p)/(c["b0"]+.5*moment))
    rr=t.zeros((nb*nu,nb*nu)); rx=t.zeros((nb*nu,m)); rz=t.zeros((nb*nu,n))
    for k in range(1,len(y)):
        r=regressors[k]; rr=rr+t.outer(r,r); rx=rx+t.outer(r,xs[k][:m]); rz=rz+t.outer(r,xs[k-1])
    new_B=t.linalg.solve(rr,rx-rz@new_A.T).T
    zz,zx,xx=stats(new_B)
    raw=[]
    for i in range(m):
        a=new_A[i]
        raw.append((xx[i]-2*(a@zx[:,i])+a@zz@a+t.trace(covs[i]@zz))/(len(y)-1))
    raw=t.stack(raw)
    floored=t.clamp(raw,min=1e-10)
    candidate=t.clamp((1-c["Q_shrinkage_rho"])*floored+c["Q_shrinkage_rho"]*floored.mean(),min=1e-10)
    new_q=t.clamp((1-c["Q_update_damping"])*q+c["Q_update_damping"]*candidate,min=1e-10)
    out=t.cat((new_A.flatten(),new_B.flatten(),new_q,t.stack(alpha_new)))
    return out, {"A_covariance":covs,"xs":t.stack(xs),"Ps":t.stack(Ps),"lag":t.stack(lag),"raw_Q":raw}


def reduced_fixture():
    rng=np.random.default_rng(360211)
    m,p,T,my,nb=2,2,9,3,2
    u=rng.normal(size=(T,1))
    regressors=np.array([[u[k,0],u[k-1,0] if k else 0.] for k in range(T)])
    c={"m":m,"p":p,"nb":nb,"n_inputs":1,"C":rng.normal(size=(my,m)),"R":.6*np.eye(my),
       "y":rng.normal(size=(T,my)),"regressors":regressors,"u":u,"a0":.001,"b0":.001,
       "diagonal_prior_precision":1e-4,"posterior_jitter":1e-8,"Q_shrinkage_rho":.25,
       "Q_update_damping":.5,"Q_floor_mode":"none","Q_floor_value":0.}
    A=np.hstack((.15*np.eye(m),-.03*np.eye(m)))
    B=.05*rng.normal(size=(m,nb))
    vector=np.r_[A.ravel(),B.ravel(),[.7,.9],[12.,15.]]
    return vector,c


def errors(a,b):
    a,b=np.asarray(a),np.asarray(b)
    return float(np.linalg.norm(a-b)/max(1.,np.linalg.norm(b))),float(np.max(abs(a-b))/max(1.,np.max(abs(b))))


def validate():
    from src.ssm import vb_fixed_point_tangent as prod
    t=tensor_backend()
    eta,c=reduced_fixture(); tensor=t.tensor(eta)
    rng=np.random.default_rng(360212)
    rows=[]; primitive=[]
    audit=prod.BranchAudit(); prod.primal_T(eta,c,audit)
    if audit.classification!="SMOOTH_BRANCH_QUALIFIED": raise ValueError("Tiny reference fixture is not smooth")
    blocks=prod.layout(c)["blocks"]
    for name in [*blocks,"mixed"]:
        v=rng.normal(size=len(eta))
        if name!="mixed":
            a,b=blocks[name]["start"],blocks[name]["stop"]
            v[:a]=0.; v[b:]=0.
        v/=np.linalg.norm(v)
        (primal,inter),(reference,dinter)=t.func.jvp(lambda z:reference_sweep(z,c),(tensor,),(t.tensor(v),))
        actual,computed=prod.sweep(prod.unpack(eta,c,v),c,capture=True)
        derivative=prod.pack(actual,c,True)
        rel,_=errors(derivative,reference.numpy())
        component=max(errors(derivative[b["start"]:b["stop"]],reference.numpy()[b["start"]:b["stop"]])[1] for b in blocks.values())
        primal_rel,_=errors(prod.pack(actual,c),primal.numpy())
        rows.append({"direction":name,"relative_error":rel,"maximum_block_scaled_component_error":component,
                     "primal_relative_error":primal_rel,"passed":rel<=1e-7 and component<=1e-6 and primal_rel<=1e-10})
        if name=="mixed":
            for key in computed:
                e,em=errors(computed[key].tangent,dinter[key].numpy())
                primitive.append({"primitive":key,"relative_error":e,"maximum_scaled_error":em,"passed":e<=1e-7 and em<=1e-6})
            for key,b in blocks.items():
                a,z=b["start"],b["stop"]
                e,em=errors(derivative[a:z],reference.numpy()[a:z])
                primitive.append({"primitive":key+"_update_independent_AD","relative_error":e,"maximum_scaled_error":em,"passed":e<=1e-7 and em<=1e-6})
    primitive.extend(primitive_checks(t,prod,rng))
    return {"reference":rows,"primitives":primitive,"backend":"torch.func.jvp CPU float64","torch_version":t.__version__,
            "dimension":len(eta),"seed_fixture":360211,"seed_directions":360212,"branch":audit.classification,
            "all_passed":all(r["passed"] for r in rows+primitive)}


def primitive_checks(t,prod,rng):
    P=prod.Pair
    H=rng.normal(size=(4,4)); H=H@H.T+np.eye(4); dH=rng.normal(size=(4,4)); dH=.5*(dH+dH.T)
    b=rng.normal(size=(4,2)); db=rng.normal(size=(4,2))
    sol=prod.solve(P(H,dH),P(b,db))
    e,em=errors(H@sol.tangent+dH@sol.value,db)
    rows=[{"primitive":"linear_solve_tangent_identity","relative_error":e,"maximum_scaled_error":em,"passed":e<=1e-12}]
    # A mean and covariance contributions to ARD are tested independently.
    eta,c=reduced_fixture(); state=prod.unpack(eta,c,np.ones_like(eta))
    _,saved=prod.sweep(state,c,capture=True)
    result,_=prod.sweep(state,c)
    A=result[0]; cov=saved["A_covariance"]
    for which in ("mean","covariance"):
        production=prod.ard_update(A,cov,c,which).tangent[~np.eye(c["m"],dtype=bool)]
        def alpha_only(a,s):
            vals=[]
            for i in range(c["m"]):
                for j in range(c["m"]):
                    if i==j: continue
                    idx=t.arange(c["p"])*c["m"]+j
                    rate=c["b0"]+.5*((a[i,idx]**2).sum()+t.diag(s[i])[idx].sum())
                    vals.append((c["a0"]+.5*c["p"])/rate)
            return t.stack(vals)
        _,ref=t.func.jvp(alpha_only,(t.tensor(A.value),t.tensor(cov.value)),
            (t.tensor(A.tangent if which=="mean" else np.zeros_like(A.value)),
             t.tensor(cov.tangent if which=="covariance" else np.zeros_like(cov.value))))
        e,em=errors(production,ref.numpy())
        rows.append({"primitive":"ARD_"+which+"_contribution","relative_error":e,"maximum_scaled_error":em,"passed":e<=1e-7 and em<=1e-6})
    # Independent one-step filter and smoother tests use generic SPD covariances.
    F=.1*rng.normal(size=(4,4)); dF=rng.normal(size=(4,4)); G=rng.normal(size=(4,2)); dG=rng.normal(size=(4,2))
    C=rng.normal(size=(3,4)); R=.6*np.eye(3); Q=.5*np.eye(4); dQ=np.diag(rng.normal(size=4))
    mu=rng.normal(size=4); dmu=rng.normal(size=4); r=rng.normal(size=2); y=rng.normal(size=3)
    primals=(mu,H,F,G,Q); tangents=(dmu,dH,dF,dG,dQ)
    def filter_ref(mu,H,F,G,Q):
        mp=F@mu+G@t.tensor(r); pp=F@H@F.T+Q; pp=.5*(pp+pp.T)
        Ct=t.tensor(C); Rt=t.tensor(R); S=Ct@pp@Ct.T+Rt; S=.5*(S+S.T); S=S+1e-10*t.trace(S)/3*t.eye(3)
        K=pp@Ct.T@t.linalg.pinv(S,rtol=1e-15); mf=mp+K@(t.tensor(y)-Ct@mp)
        J=t.eye(4)-K@Ct; pf=J@pp@J.T+K@Rt@K.T; pf=.5*(pf+pf.T)
        return mp,pp,mf,pf
    ref,dref=t.func.jvp(filter_ref,tuple(t.tensor(x) for x in primals),tuple(t.tensor(x) for x in tangents))
    out=prod.filter_step(*[P(a,b) for a,b in zip(primals,tangents)],C,R,r,y)
    for key,x,z in zip(("pred_mean","pred_covariance","filtered_mean","Joseph_covariance"),out[:4],dref):
        e,em=errors(x.tangent,z.numpy()); rows.append({"primitive":"filter_"+key,"relative_error":e,"maximum_scaled_error":em,"passed":e<=1e-7 and em<=1e-6})
    inputs=(mu,H,mu+.1,H+np.eye(4),mu-.2,H+.5*np.eye(4),F)
    ds=(dmu,dH,dmu,dH,dmu,dH,dF)
    def rts_ref(mf,pf,mp,pp,ms,ps,f):
        J=pf@f.T@t.linalg.pinv(pp,rtol=1e-15)
        val=pf+J@(ps-pp)@J.T
        return mf+J@(ms-mp),.5*(val+val.T),ps@J.T
    _,refs=t.func.jvp(rts_ref,tuple(t.tensor(x) for x in inputs),tuple(t.tensor(x) for x in ds))
    outputs=prod.rts_step(*[P(a,b) for a,b in zip(inputs,ds)])
    for name,x,z in zip(("mean","covariance","lag_moment"),outputs,refs):
        e,em=errors(x.tangent,z.numpy()); rows.append({"primitive":"RTS_"+name,"relative_error":e,"maximum_scaled_error":em,"passed":e<=1e-7 and em<=1e-6})
    asym=np.linalg.norm(outputs[1].tangent-outputs[1].tangent.T)
    rows.append({"primitive":"covariance_tangent_symmetry","relative_error":float(asym),"maximum_scaled_error":float(asym),"passed":asym<=1e-12})
    return rows
