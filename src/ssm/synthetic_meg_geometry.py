"""Fixed synthetic magnetometer geometry and the specified dipole-inspired kernel.

This is not a real MEG, Sarvas or BEM forward solution. No external data or
random correlated-factor matrix is used. Selection has no dynamics/truth input.
"""
import numpy as np
from src.ssm.meg_observation_geometry import whiten,information_geometry


def fibonacci_hemisphere(count, seed, radius=1.):
    index = np.arange(count)
    z = (index+.5)/count
    phase = np.random.default_rng(seed).uniform(0,2*np.pi)
    angle = index*np.pi*(3-np.sqrt(5))+phase
    radial = np.sqrt(1-z*z)
    return radius*np.column_stack((radial*np.cos(angle),radial*np.sin(angle),z))


def sensor_geometry(count, seed):
    positions = fibonacci_hemisphere(count,seed)
    return positions,positions/np.linalg.norm(positions,axis=1,keepdims=True)


def source_geometry(count, position_seed, depth_seed, orientation_seed, radii=(.55,.75)):
    unit = fibonacci_hemisphere(count,position_seed)
    radius = np.random.default_rng(depth_seed).uniform(*radii,size=count)
    positions = unit*radius[:,None]
    horizontal = np.linalg.norm(unit[:,:2],axis=1)
    e_phi = np.column_stack((-unit[:,1]/horizontal,unit[:,0]/horizontal,np.zeros(count)))
    e_theta = np.cross(e_phi,unit)
    phase = np.random.default_rng(orientation_seed).uniform(0,2*np.pi,size=count)
    q = np.cos(phase)[:,None]*e_theta+np.sin(phase)[:,None]*e_phi
    return positions,q,radius,phase


def forward_kernel(sensors, normals, sources, orientations):
    displacement = np.asarray(sensors)[:,None,:]-np.asarray(sources)[None,:,:]
    distance = np.linalg.norm(displacement,axis=-1)
    if np.any(distance <= 0):
        raise ValueError("Sources and sensors cannot coincide")
    field = np.cross(np.asarray(orientations)[None,:,:],displacement)/distance[:,:,None]**3
    return np.einsum("mk,mjk->mj",normals,field)


def candidate_observability(C, R):
    cw = whiten(C,R)
    obs = np.sum(cw*cw,axis=0)
    norms = np.linalg.norm(C,axis=0)
    cutoff = max(np.max(norms)*np.finfo(float).eps*max(C.shape),np.finfo(float).tiny)
    valid = np.isfinite(C).all(axis=0)&(norms > cutoff)&np.isfinite(obs)
    ordered = sorted(np.flatnonzero(valid),key=lambda k:(obs[k],k))
    excluded = set(ordered[:int(np.floor(.2*len(ordered)))])
    percentiles = np.full(C.shape[1],np.nan)
    for rank,k in enumerate(ordered):
        percentiles[k] = (rank+1)/len(ordered)
    denominator = np.sqrt(np.outer(obs,obs))
    coherence = np.divide(cw.T @ cw,denominator,out=np.zeros_like(denominator),where=denominator>0)
    return {"observability":obs,"valid":valid,"percentile":percentiles,
            "excluded":np.array([k in excluded for k in range(C.shape[1])]),"coherence":coherence,
            "numerically_zero_norm_threshold":cutoff}


def select_sources(positions, audit, count=20, thresholds=(.95,.98)):
    xyz = np.asarray(positions)
    eligible = np.flatnonzero(audit["valid"]&~audit["excluded"])
    side = np.where(xyz[:,0]<0,"lh","rh")
    if len(eligible)<count:
        raise ValueError("Too few sources after the predeclared bottom-20% exclusion")
    quotas = {"lh":count//2,"rh":count-count//2}
    for h,other in (("lh","rh"),("rh","lh")):
        available = int(np.sum(side[eligible]==h))
        if available<quotas[h]:
            quotas[other] += quotas[h]-available
            quotas[h] = available
    attempts = []
    for threshold in thresholds:
        selected,counts = [],{"lh":0,"rh":0}
        while len(selected)<count:
            coherent = [int(k) for k in eligible if k not in selected and
                        (not selected or np.max(abs(audit["coherence"][k,selected])) <= threshold)]
            pool = [k for k in coherent if counts[side[k]]<quotas[side[k]]]
            # Hemispheric balance is preferred where feasible, never a reason to
            # relax the physical-coherence limit beyond its predeclared value.
            if not pool:
                pool = coherent
            if not pool:
                break
            if selected:
                distance = {k:np.linalg.norm(xyz[k]-xyz[selected],axis=1).min() for k in pool}
            else:
                centroid = xyz[eligible].mean(axis=0)
                distance = {k:np.linalg.norm(xyz[k]-centroid) for k in pool}
            chosen = min(pool,key=lambda k:(-distance[k],k))
            selected.append(chosen)
            counts[side[chosen]] += 1
        attempts.append({"coherence_limit":threshold,"n_selected":len(selected),"hemisphere_counts":counts})
        if len(selected)==count:
            return np.array(selected,dtype=int),threshold,attempts
    raise ValueError(f"Cannot obtain {count} sources at coherence .95 or .98: {attempts}")


def geometry_summary(C,R):
    summary,obs,mu = information_geometry(C,R)
    pair = abs(mu[np.triu_indices(C.shape[1],1)])
    summary.update(smallest_singular_value=summary[f"singular_value_{C.shape[1]}"],
                   largest_singular_value=summary["singular_value_1"],q95_abs_coherence=float(np.quantile(pair,.95)),
                   observability_min=float(obs.min()),observability_median=float(np.median(obs)),
                   observability_max=float(obs.max()))
    return summary,obs,mu


def static_gate(summary, selected_percentiles, target_rank=20):
    passed = bool(summary["rank"]==target_rank and summary["max_abs_coherence"] <= .98
                  and summary["entropy_effective_rank"]>=7 and summary["condition_number"]<=1e4
                  and np.min(selected_percentiles)>.20)
    warning = bool(summary["condition_number"]>1e3 or summary["entropy_effective_rank"]<10)
    return passed,warning


def correlated_sensor_noise(sensors, variance, rho=.25):
    distance = np.linalg.norm(np.asarray(sensors)[:,None,:]-np.asarray(sensors)[None,:,:],axis=-1)
    nearest = np.where(np.eye(len(sensors),dtype=bool),np.inf,distance).min(axis=1)
    length = 1.5*float(np.median(nearest))
    if length<=0:
        raise ValueError("Distinct sensor positions are required")
    kernel = np.exp(-distance**2/(2*length**2))
    R = variance*((1-rho)*np.eye(len(sensors))+rho*kernel)
    eigen = np.linalg.eigvalsh(R)
    if eigen[0]<=0:
        raise ValueError("Synthetic R1 must be positive definite without substantive flooring")
    probability = eigen/eigen.sum()
    return R,{"rho_R":rho,"ell_R":length,"minimum_eigenvalue":float(eigen[0]),
        "condition_number":float(eigen[-1]/eigen[0]),
        "entropy_effective_rank":float(np.exp(-np.sum(probability*np.log(probability)))),
        "max_offdiagonal_correlation":float(np.max(abs(kernel-np.eye(len(R))))*rho),
        "symmetry_error":float(np.linalg.norm(R-R.T)),"stabilization_applied":False}
