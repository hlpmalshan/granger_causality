"""Geometry-only current, column-pivoted QR and greedy logdet diagnostics."""
import numpy as np
from src.ssm.synthetic_meg_geometry import source_geometry,candidate_observability,select_sources,geometry_summary
from src.ssm.meg_observation_geometry import whiten
from src.ssm.synthetic_meg_geometry import forward_kernel
from src.stats.oracle_boundary_support import HROOT,SELECTORS,unit


def describe(C,meta,config,monitor):
    R=config['R_scalar']*np.eye(C.shape[0])
    with monitor.stage('STATIC_GEOMETRY_METRICS'):
        summary,obs,coherence=geometry_summary(C,R)
        _,singular,Vt=np.linalg.svd(C,full_matrices=False)
        nweak=max(1,int(np.ceil(.2*C.shape[1])))
        weak=np.sum(Vt[-nweak:]**2,axis=0)
        pair=np.abs(coherence).copy()
        np.fill_diagonal(pair,0.)
        m=C.shape[1]
        static_checks={'rank':summary['rank']==m,'condition':summary['condition_number']<=25.,
            'entropy':summary['entropy_effective_rank']>=(34 if m==84 else .4*m),
            'stable':summary['stable_rank']>=(12 if m==84 else .143*m),'coherence':summary['max_abs_coherence']<=.85}
        summary.update(meta)
        summary.update(M_x=m,M_y=C.shape[0],static_qualified=bool(all(static_checks.values())),
            weak_subspace_dimension=nweak,scaled_median_gain=float(np.median(np.sqrt(obs))))
    return {'C':C,'R':R,'summary':summary,'observability':obs,'coherence':coherence,
        'per_source_max_coherence':pair.max(axis=1),'weak_loading':weak,'singular_values':singular,
        'static_checks':static_checks,'geometry_id':meta['geometry_id']}


def normalize(raw,reference,R):
    before=float(np.median(np.linalg.norm(whiten(raw,R),axis=0)))
    gamma=reference/before
    return gamma*raw,{'unscaled_median_gain':before,'gamma':gamma,'scaled_median_gain':reference,'column_normalization':False}


def load_original_pool():
    import json
    marker=json.loads((HROOT/'_COMPLETED.json').read_text())
    geometry=unit(HROOT,marker['configuration_digest'],'geometry')
    if geometry is None or geometry['C'].shape!=(155,84):
        raise ValueError('Missing exact committed 37H geometry artifact')
    return geometry


def master_pool(original,config,monitor):
    count=max(config['pools'])-len(original['source_positions'])
    seed=config['master_source_seed']
    xyz,q,radii,phase=source_geometry(count,seed,seed+1,seed+2,(.55,.75))
    positions=np.vstack((original['source_positions'],xyz))
    orientations=np.vstack((original['source_orientations'],q))
    with monitor.stage('STATIC_GEOMETRY_METRICS'):
        added=forward_kernel(original['sensors'],original['normals'],xyz,q)
    return {'positions':positions,'orientations':orientations,'forward':np.column_stack((original['candidate_forward'],added)),
        'original_prefix_length':336,'master_seed':seed,'radii':np.r_[original['radii'],radii],
        'orientation_phase':np.r_[original['orientation_phase'],phase]}


def rrqr_columns(cw,count,guard=None):
    """Deterministic column-pivoted QR, with two-pass modified Gram-Schmidt."""
    residual=np.array(cw,dtype=float,copy=True)
    selected=[]
    for k in range(count):
        if guard:
            guard()
        scores=np.sum(residual*residual,axis=0)
        scores[selected]=-np.inf
        j=int(np.argmax(scores))
        if not np.isfinite(scores[j]) or scores[j]<=0:
            raise np.linalg.LinAlgError('RRQR candidate columns lost numerical rank')
        selected.append(j)
        q=residual[:,j]/np.sqrt(scores[j])
        for _ in range(2):
            residual-=np.outer(q,q@residual)
    return np.asarray(selected,dtype=int)


def logdet_columns(cw,count,factor=1e-8,guard=None):
    """Exact regularized Gram logdet increments through Schur complements."""
    norms=np.sum(cw*cw,axis=0)
    ridge=float(factor*norms.sum()/cw.shape[1])
    projections=np.zeros((count,cw.shape[1]))
    selected=[]
    for k in range(count):
        if guard:
            guard()
        schur=norms+ridge-np.sum(projections[:k]**2,axis=0)
        schur[selected]=-np.inf
        j=int(np.argmax(schur))
        if not np.isfinite(schur[j]) or schur[j]<=0:
            raise np.linalg.LinAlgError('Nonpositive LOGDET Schur complement')
        cross=cw[:,j]@cw
        if k:
            cross-=projections[:k,j]@projections[:k]
        projections[k]=cross/np.sqrt(schur[j])
        projections[k,j]=np.sqrt(schur[j])
        selected.append(j)
    return np.asarray(selected,dtype=int),ridge


def select_geometry(pool,count,pool_size,selector,config,monitor,guard=None):
    raw=pool['forward'][:,:pool_size]
    positions=pool['positions'][:pool_size]
    R=config['R_scalar']*np.eye(config['M_y'])
    extra={}
    with monitor.stage({'CURRENT_SELECTOR':'CURRENT_SOURCE_SELECTION','RRQR_SELECTOR':'RRQR_SOURCE_SELECTION',
                       'LOGDET_SELECTOR':'LOGDET_SOURCE_SELECTION'}[selector]):
        if selector=='CURRENT_SELECTOR':
            audit=candidate_observability(raw,R)
            chosen,limit,attempts=select_sources(positions,audit,count=count,thresholds=tuple(config['coherence_thresholds']))
            extra.update(coherence_selection_limit=limit,coherence_relaxed=limit>.85,selection_attempts=attempts)
        else:
            cw=whiten(raw,R)
            valid=np.isfinite(cw).all(axis=0)&(np.linalg.norm(cw,axis=0)>0)
            candidates=np.flatnonzero(valid)
            if selector=='RRQR_SELECTOR':
                indices=rrqr_columns(cw[:,candidates],count,guard)
            elif selector=='LOGDET_SELECTOR':
                indices,ridge=logdet_columns(cw[:,candidates],count,config['LOGDET_lambda_factor'],guard)
                extra['logdet_lambda']=ridge
            else:
                raise ValueError('Unrecognized geometry selector')
            chosen=candidates[indices]
        C,gain=normalize(raw[:,chosen],config['gain_reference'],R)
    name=f'{selector}_{pool_size}_{count}'
    geometry=describe(C,{'geometry_id':name,'selector':selector,'candidate_pool':pool_size,**gain},config,monitor)
    geometry.update(selected_sources=chosen,selection_details=extra)
    geometry['summary'].update({k:v for k,v in extra.items() if k!='selection_attempts'})
    return geometry


def pareto_shortlist(geometries,limit=4):
    names=('condition_number','entropy_effective_rank','stable_rank','max_abs_coherence')
    costs={g['geometry_id']:np.array([g['summary'][k]*sign for k,sign in zip(names,(1,-1,-1,1))]) for g in geometries}
    front=[]
    for g in geometries:
        c=costs[g['geometry_id']]
        dominated=any(np.all(other<=c) and np.any(other<c) for key,other in costs.items() if key!=g['geometry_id'])
        g['summary']['pareto_non_dominated']=not dominated
        if not dominated:
            front.append(g)
    front.sort(key=lambda g:(g['summary']['condition_number'],-g['summary']['entropy_effective_rank'],
        -g['summary']['stable_rank'],g['summary']['max_abs_coherence'],g['summary']['candidate_pool'],SELECTORS.index(g['summary']['selector'])))
    return front[:limit]
