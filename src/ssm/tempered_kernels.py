"""The twelve predeclared 37G within-edge lag-covariance architectures."""
import numpy as np
from src.ssm.gp_group_ard import lag_kernel
from src.ssm.hybrid_gp_refit import array_hash

METHODS=("G0_IDENTITY","G1_DI_DECAY","G2_TDC_025","G3_TDC_050","G4_TDC_075","G5_TDC_100_CURRENT",
         "G6_SS2","G7_SIGNED_DC","P1_DC_CORE_DI_RESCUE","P2_DC_CORE_TDC025_RESCUE",
         "P3_DC_CORE_TDC050_RESCUE","P4_SS2_CORE_DI_RESCUE")
IDENTITY=METHODS[0]
CURRENT=METHODS[5]


def normalize(raw):
    raw=np.asarray(raw,float)
    result=(raw+raw.T)/2
    result=result*(5/np.trace(result))+1e-8*np.eye(5)
    np.linalg.cholesky(result)
    result.setflags(write=False)
    return result


def kernel_definitions():
    lag=np.arange(5)
    D=np.diag(.6**lag)
    root=np.diag(.6**(lag/2))
    R0=np.exp(-np.abs(lag[:,None]-lag[None,:])/4)
    raw_dc=(.6**((lag[:,None]+lag[None,:])/2))*R0
    # Use the identical historical arithmetic for the G5 reference so its
    # saved fits and kernel hashes can be reused bit for bit.
    current=lag_kernel(5,4.,.6)
    np.testing.assert_allclose(current,normalize(raw_dc),rtol=0,atol=2e-15)
    beta=.6**(1/3)
    t=lag+1
    maximum=np.maximum(t[:,None],t[None,:])
    ss2=.5*beta**(t[:,None]+t[None,:]+maximum)-(1/6)*beta**(3*maximum)
    sign=np.diag([1,-1,1,-1,1])
    matrices={IDENTITY:np.eye(5),METHODS[1]:normalize(D),CURRENT:current,
        METHODS[6]:normalize(ss2),METHODS[7]:normalize(sign@raw_dc@sign)}
    for method,eta in zip(METHODS[2:5],(.25,.50,.75)):
        matrices[method]=normalize(root@((1-eta)*np.eye(5)+eta*R0)@root)
    definitions={}
    for index,method in enumerate(METHODS[:8]):
        K=matrices[method]
        definitions[method]={"method_id":method,"method_index":index,"architecture":"global",
            "core_kernel":K.tolist(),"rescue_kernel":K.tolist(),"kernel_SHA256":array_hash(K),
            "rescue_kernel_SHA256":array_hash(K),"effective_eta":[None,0.,.25,.5,.75,1.,None,None][index]}
    for index,(method,core,rescue) in enumerate(((METHODS[8],CURRENT,METHODS[1]),(METHODS[9],CURRENT,METHODS[2]),
        (METHODS[10],CURRENT,METHODS[3]),(METHODS[11],METHODS[6],METHODS[1])),8):
        definitions[method]={"method_id":method,"method_index":index,"architecture":"provenance_aware",
            "core_kernel":matrices[core].tolist(),"rescue_kernel":matrices[rescue].tolist(),
            "kernel_SHA256":array_hash(matrices[core]),"rescue_kernel_SHA256":array_hash(matrices[rescue]),
            "core_classes":[1,2],"rescue_classes":[3],"effective_eta":None}
    return definitions


def definition(method):
    if method not in METHODS:
        raise ValueError("Unregistered 37G kernel; post-hoc candidates are forbidden")
    return kernel_definitions()[method]


def provenance(ranks,sources):
    m=len(sources)
    classes=np.full((m,m),4,dtype=np.int8)
    for i,row in enumerate(sources):
        alpha={j for j in range(m) if j!=i and ranks["ALPHA"][i,j]<=8}
        moment={j for j in range(m) if j!=i and ranks["MOMENT"][i,j]<=8}
        if set(row)!={i}|alpha|moment:
            raise ValueError("Frozen 37F support/provenance mismatch")
        classes[i,list(alpha&moment)]=1
        classes[i,list(alpha-moment)]=2
        classes[i,list(moment-alpha)]=3
        classes[i,i]=0
    classes.setflags(write=False)
    return classes
