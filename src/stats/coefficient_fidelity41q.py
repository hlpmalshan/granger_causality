"""Support-conditioned error decomposition and fixed-nuisance interventions."""
from itertools import combinations
from math import factorial

import numpy as np

from src.stats import weighted_relevance41o as o
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius

OFF=o.OFF
ZERO=1e-12
RADIUS=.995
FACTORS=('magnitude','direction','inactive','self')
NAMED={'BASE':0,'ORACLE-MAG':1,'ORACLE-DIR':2,'ORACLE-ACTIVE':3,'ORACLE-INACTIVE':4,
       'ORACLE-SELF':8,'ORACLE-CROSS':7,'ORACLE-A':15}


def polar(a,truth):
    estimate,actual=np.linalg.norm(a,axis=0),np.linalg.norm(truth,axis=0)
    active=(actual>0)&OFF
    valid=active&(estimate>ZERO)
    cosine=np.full(actual.shape,np.nan)
    cosine[valid]=np.clip(np.sum(a[:,valid]*truth[:,valid],axis=0)/(estimate[valid]*actual[valid]),-1,1)
    error=np.sum((a-truth)**2,axis=0)
    magnitude=np.where(valid,(estimate-actual)**2,0.)
    directional=np.where(valid,2*estimate*actual*(1-cosine),0.)
    np.testing.assert_allclose((magnitude+directional)[valid],error[valid],rtol=1e-9,atol=1e-14)
    return dict(estimated_magnitude=estimate,true_magnitude=actual,cosine=cosine,active=active,valid=valid,
                error=error,magnitude_energy=magnitude,directional_energy=directional)


def substitute(a,truth,bits,info):
    out=a.copy()
    active,valid=info['active'],info['valid']
    if bits&3==3:
        out[:,active]=truth[:,active]
    elif bits&1:
        out[:,valid]*=info['true_magnitude'][valid]/info['estimated_magnitude'][valid]
    elif bits&2:
        out[:,active]=truth[:,active]*(info['estimated_magnitude'][active]/info['true_magnitude'][active])
    if bits&4:
        out[:,OFF&~active]=0.
    if bits&8:
        out[:,~OFF]=truth[:,~OFF]
    return out


def energy(info):
    active=info['active']
    parts=dict(magnitude=info['magnitude_energy'].sum(),direction=info['directional_energy'].sum(),
               inactive=info['error'][OFF&~active].sum(),self_dynamics=info['error'][~OFF].sum(),
               unresolved_active=info['error'][active&~info['valid']].sum())
    total=sum(parts.values())
    cross=total-parts['self_dynamics']
    np.testing.assert_allclose(total,info['error'].sum(),rtol=1e-11)
    return dict(parts,total=total,cross_total=cross,**{key+'_fraction':val/max(total,1e-30) for key,val in parts.items()},
                **{key+'_cross_fraction':val/max(cross,1e-30) for key,val in parts.items() if key!='self_dynamics'})


def metrics(A,data,config):
    radius=var_companion_spectral_radius(A)
    if radius>=RADIUS:
        return dict(spectral_radius=radius,status='UNSTABLE'),None
    out,gc=o.g.diagnostics(np.hstack(A),np.diag(data['param']['Q']),data,config)
    if gc is None or not np.isfinite(gc).all():
        raise ArithmeticError('Nonfinite GC for stable substitution')
    squared=(gc-data['true_gc'])[:,OFF]**2
    out.update(status='VALID',GC_SSE=squared.sum())
    for name,band in zip(('low','mid','high'),np.array_split(squared,3)):
        out[f'GC_RMSE_{name}']=np.sqrt(band.mean())
    return out,gc


def attribution(values):
    if len(values)!=16 or any(v['status']!='VALID' for v in values.values()):
        return [],[]
    error={key:value['GC_SSE'] for key,value in values.items()}
    rows=[]
    for i,name in enumerate(FACTORS):
        factor=1<<i
        share=sum(factorial(bits.bit_count())*factorial(3-bits.bit_count())/24*
                  (error[bits]-error[bits|factor]) for bits in range(16) if not bits&factor)
        rows.append(dict(factor=name,GC_SSE_reduction=share))
    np.testing.assert_allclose(sum(r['GC_SSE_reduction'] for r in rows),error[0]-error[15],atol=1e-10)
    interaction=[]
    for i,j in combinations(range(4),2):
        a,b=1<<i,1<<j
        changes=[error[k|a]+error[k|b]-error[k|a|b]-error[k] for k in range(16) if not k&(a|b)]
        interaction.append(dict(factor_a=FACTORS[i],factor_b=FACTORS[j],
                                baseline_interaction=changes[0],mean_interaction=np.mean(changes)))
    return rows,interaction


def gain_estimate(A,eligible,gain):
    result=A.copy()
    result[:,eligible]*=gain
    return result
