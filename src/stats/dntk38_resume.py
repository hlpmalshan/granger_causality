"""Narrow, checksum-pinned compatibility for the user-authorized Lasso stop fix.

Legacy artifacts retain their original bytes and numerical digest. Only this
explicit revision may read them under the new execution configuration.
"""
import json
from functools import lru_cache
from pathlib import Path
from src.stats.gp_moment_meg_support import file_hash,filesystem_path
from src.utils.qshrink38_io import atomic_json,unit as original_unit
from src.utils.edge_uq_experiment_support import configuration_digest

SNAPSHOT='kkt_resume_snapshot.json'
AUTHORIZATION='kkt_resume_authorization.json'
CHANGED_SOURCES={'src/varx/dntk38_solvers.py','src/stats/dntk38_support.py','src/utils/dntk38_io.py',
    'src/stats/dntk38_execution.py','src/stats/dntk38_validation.py','experiments/experiment_38k_frozen_posterior_dantzig.py',
    'docs/dntk38_implementation.md'}


def snapshot(root):
    root=Path(root)
    if (root/SNAPSHOT).exists():
        return json.loads((root/SNAPSHOT).read_text())
    old=json.loads((root/'experiment_config.json').read_text()); digest=configuration_digest(old)
    archive=root/'revisions'/('lasso_kkt_'+digest[:12])
    archived=json.loads((archive/'experiment_config.json').read_text())
    if archived!=old:
        raise ValueError('The pre-fix configuration archive does not match the stopped run')
    artifacts={}; compressed={}; checkpoints={}; clocks={}
    for p in sorted((root/'artifacts').glob('*.pkl')):
        sha=file_hash(p); side=json.loads(p.with_suffix('.sha256.json').read_text())
        if side['SHA256']!=sha:
            raise ValueError('Legacy artifact integrity failed: '+str(p))
        artifacts[p.stem]=sha
    for p in sorted((root/'artifacts').glob('*.npz.json')):
        rec=json.loads(p.read_text()); source=p.parent/rec['file']
        if rec['configuration_digest']!=digest or file_hash(source)!=rec['SHA256']:
            raise ValueError('Legacy compressed posterior integrity failed')
        compressed[p.name.removesuffix('.npz.json')]=dict(pointer_SHA256=file_hash(p),file=rec['file'],SHA256=rec['SHA256'])
    for p in sorted((root/'checkpoints').glob('*/path.pkl.model.json')):
        rec=json.loads(p.read_text()); source=p.parent/rec['state_file']
        if rec['configuration_digest']!=digest or file_hash(source)!=rec['state_SHA256']:
            raise ValueError('Legacy path checkpoint integrity failed')
        checkpoints[p.parent.name]=dict(pointer_SHA256=file_hash(p),state_file=rec['state_file'],state_SHA256=rec['state_SHA256'])
    for p in sorted((root/'logs').glob('*_clock.json')):
        clocks[p.name]=file_hash(p)
    count=lambda prefix:sum(n.startswith(prefix) for n in artifacts)
    if count('POST_')!=54 or not json.loads((root/'posterior_replay_gate.json').read_text())['passed']:
        raise ValueError('This revision requires the completed54-posterior replay gate')
    value=dict(legacy_digest=digest,archive=str(archive),old_config_SHA256=file_hash(archive/'experiment_config.json'),
        artifacts=artifacts,compressed=compressed,checkpoints=checkpoints,clocks=clocks,
        completed_posteriors=count('POST_'),completed_comparisons=count('FIT_'),completed_target_methods=count('RW_'),
        legacy_validation_SHA256=file_hash(root/'implementation_validation.json'),
        change='User authorized only Lasso coefficient-change+KKT stopping and higher Lasso iteration cap; preserve all accepted work')
    atomic_json(value,root/SNAPSHOT)
    return value


def revision_config(root):
    root=Path(root)
    from src.stats.dntk38_memory_resume import revision as memory_revision
    memory=memory_revision(root)
    if memory is not None:
        return memory
    from src.stats.dntk38_group_resume import revision
    group=revision(root)
    if group is not None:
        return group
    if not (root/SNAPSHOT).exists():
        return None
    data=json.loads((root/SNAPSHOT).read_text())
    return dict(kind='LASSO_KKT_STOP_V2',legacy_digest=data['legacy_digest'],snapshot_SHA256=file_hash(root/SNAPSHOT))


def compatible(old,new):
    allowed={'implementation_hashes','execution_revision','solver_options'}
    if {k:v for k,v in old.items() if k not in allowed}!={k:v for k,v in new.items() if k not in allowed}:
        raise ValueError('Scientific configuration changed beyond the authorized Lasso stop fix')
    expected=dict(old['solver_options'],lasso_max_iterations=500000)
    if new['solver_options']!=expected or expected['proximal_KKT_relative_tolerance']!=1e-7:
        raise ValueError('Only Lasso cap500000 may change; the existing KKT requirement must remain1e-7')
    for p,sha in old['implementation_hashes'].items():
        if p not in CHANGED_SOURCES and new['implementation_hashes'].get(p)!=sha:
            raise ValueError('Unapproved source change while reusing old fits: '+p)
    for p in set(new['implementation_hashes'])-set(old['implementation_hashes']):
        if not Path(p).name.startswith(('dntk38_','test_dntk38_')):
            raise ValueError('Unapproved new source in compatible resume: '+p)


def authorize(root,cfg,digest):
    if cfg.get('execution_revision',{}).get('kind')=='BOUNDED_COORDINATOR_MEMORY_V4':
        from src.stats.dntk38_memory_resume import authorize as memory_authorize
        return memory_authorize(root,cfg,digest)
    if cfg.get('execution_revision',{}).get('kind')=='GROUP_LASSO_KKT_STOP_V3':
        from src.stats.dntk38_group_resume import authorize as group_authorize
        return group_authorize(root,cfg,digest)
    root=Path(root); data=json.loads((root/SNAPSHOT).read_text()); archived=Path(data['archive'])/'experiment_config.json'
    if file_hash(archived)!=data['old_config_SHA256']:
        raise ValueError('Original configuration archive changed')
    old=json.loads(archived.read_text()); compatible(old,cfg)
    for p,sha in old['implementation_hashes'].items():
        if Path(p).name.startswith(('dntk38_','test_dntk38_')) or Path(p).name=='experiment_38k_frozen_posterior_dantzig.py':
            if file_hash(Path(data['archive'])/'sources'/Path(p).name)!=sha:
                raise ValueError('Original archived source differs from the stopped run: '+p)
    original_validation=Path(data['archive'])/'implementation_validation.json'
    if file_hash(original_validation)!=data['legacy_validation_SHA256'] or not json.loads(original_validation.read_text())['passed']:
        raise ValueError('Original implementation qualification is not intact')
    if configuration_digest(old)!=data['legacy_digest'] or cfg['execution_revision']['snapshot_SHA256']!=file_hash(root/SNAPSHOT):
        raise ValueError('Resume provenance or numerical digest changed')
    for name,sha in data['artifacts'].items():
        if file_hash(root/'artifacts'/(name+'.pkl'))!=sha:
            raise ValueError('Original completed work changed: '+name)
        if name.startswith('RW_') and name.endswith('1'):
            row=original_unit(root,data['legacy_digest'],name)
            for point in row['path']['points']:
                record=point['row']
                if not record.get('analytic_endpoint') and (not record.get('KKT_residual',float('inf'))<=1e-7*record['constraint_scale']):
                    raise ValueError('A legacy accepted Lasso point lacks its unchanged KKT certificate')
    value=dict(new_digest=digest,legacy_digest=data['legacy_digest'],snapshot_SHA256=file_hash(root/SNAPSHOT),
        completed_posteriors_preserved=data['completed_posteriors'],completed_comparisons_preserved=data['completed_comparisons'],
        completed_target_methods_preserved=data['completed_target_methods'],legacy_bytes_preserved=True,
        accepted_estimates_remain_KKT_certified=True,authorized_change='Lasso stopping only; unchanged1e-7 KKT, Lasso cap500000')
    previous=root/AUTHORIZATION
    if previous.exists() and json.loads(previous.read_text())!=value:
        raise ValueError('An already-authorized resume has a different source/configuration digest')
    atomic_json(value,previous); _legacy.cache_clear()
    return value


@lru_cache(maxsize=8)
def _legacy(root,digest):
    root=Path(root); path=root/AUTHORIZATION
    if not path.exists():
        return None
    auth=json.loads(path.read_text())
    if auth['new_digest']!=digest:
        return None
    snapshot_file=auth.get('snapshot_file',SNAPSHOT)
    if file_hash(root/snapshot_file)!=auth['snapshot_SHA256']:
        raise ValueError('Authorized legacy snapshot changed')
    return json.loads((root/snapshot_file).read_text())


def legacy_artifact(root,digest,name):
    data=_legacy(str(Path(root).resolve()),digest)
    if data is None or name not in data['artifacts']:
        return None
    rec=data['artifacts'][name]; sha=rec['SHA256'] if isinstance(rec,dict) else rec
    if file_hash(Path(root)/'artifacts'/(name+'.pkl'))!=sha:
        raise ValueError('Legacy artifact differs from authorized snapshot: '+name)
    return rec['digest'] if isinstance(rec,dict) else data['legacy_digest']


def legacy_checkpoint(root,digest,name):
    data=_legacy(str(Path(root).resolve()),digest)
    if data is None or name not in data['checkpoints']:
        return None
    rec=data['checkpoints'][name]; folder=Path(root)/'checkpoints'/name
    if file_hash(folder/(rec.get('logical_name','path.pkl')+'.model.json'))!=rec['pointer_SHA256'] or file_hash(folder/rec['state_file'])!=rec['state_SHA256']:
        raise ValueError('Legacy path checkpoint changed: '+name)
    return rec.get('digest',data['legacy_digest'])


def legacy_logical_name(root,digest,name):
    data=_legacy(str(Path(root).resolve()),digest)
    return data['checkpoints'][name].get('logical_name','path.pkl') if data and name in data['checkpoints'] else 'path.pkl'


def legacy_clock(root,digest,path):
    data=_legacy(str(Path(root).resolve()),digest)
    return bool(data and Path(path).name in data['clocks'] and file_hash(path)==data['clocks'][Path(path).name])


def validate_frozen_lasso(root,cfg,digest):
    """Regression and native solver checks using saved G/h only: zero E-steps."""
    import numpy as np
    from src.varx.dntk38_profile import profile
    from src.varx.dntk38_path import path
    from src.varx.dntk38_solvers import solve,maximum,proximal,LASSO
    from src.ssm.em_varx_p_known_c_group_lasso_posterior_moments import _group_proximal_gradient_core
    from src.utils.gp_nonvar_model_checkpoint import load_model
    from src.utils.dntk38_io import unit
    data=_legacy(str(Path(root).resolve()),digest)
    if data is None:
        raise ValueError('Frozen Lasso resume validation requires the explicit compatibility authorization')
    key='370101r2_r000'; target=12; name=f'RW_{key}_T{target:02d}1'
    post=unit(root,digest,'POST_'+key+'_T'); problem=profile(post['G'],post['H'][:,target],target,cfg['p'],cfg['M_x'])
    G,h=problem['Gs'],problem['hs']; n=len(h); L=float(np.linalg.eigvalsh(G)[-1]); penalty=.5*maximum(h,problem['groups'],LASSO)
    legacy=legacy_checkpoint(root,digest,name)
    if legacy is None:
        raise ValueError('Missing original failed-target path checkpoint')
    state=load_model(filesystem_path(root)/'checkpoints'/name/'path.pkl',legacy)
    initial=state.values[float(1.).hex()]['theta'].copy()
    old,iterations,converged=_group_proximal_gradient_core(np.ascontiguousarray(G),np.ascontiguousarray(h),np.zeros(n),
        np.arange(n,dtype=np.int64)[:,None],np.ones(n,dtype=np.int64),penalty,initial.copy(),1/L,100000,1e-10)
    groups=[np.array([j]) for j in range(n)]
    old_kkt=float(np.max(abs(L*(old-proximal(old-(G@old-h)/L,groups,penalty/L)))))
    if not converged or iterations!=550 or not np.isclose(old_kkt,1.6562553624314972e-7,rtol=1e-7,atol=1e-14):
        raise ValueError('The saved failed problem did not reproduce the original550-iteration stopping defect')
    result=solve(G,h,problem['groups'],LASSO,penalty,cfg['solver_options'],initial)
    continuation=solve(G,h,problem['groups'],LASSO,penalty,cfg['solver_options'],old)
    bound=cfg['solver_options']['proximal_KKT_relative_tolerance']*max(1.,np.max(abs(h)))
    if result['row']['KKT_residual']>bound or not result['row']['coefficient_change_only_stops_rejected']:
        raise ValueError('The corrected solver did not reject and refine the old premature convergence')
    checks=[]; posterior_checks=[]
    for code,regime in (('T','TRUE_POST'),('I','IND_POST'),('F','POST_38F')):
        p=unit(root,digest,'POST_370102r0_r000_'+code); problem=profile(p['G'],p['H'][:,0],0,cfg['p'],cfg['M_x'])
        saved=unit(root,digest,'S_370102r0_r000')['support']['retained']; K=int(saved[0].sum()-bool(saved[0,0]))
        trial=path(problem['Gs'],problem['hs'],problem['groups'],LASSO,K,cfg['solver_options'])
        checks.extend(dict(r['row'],posterior_regime=regime) for r in trial['points'])
        posterior_checks.append(dict(p['info']['diagnostics'],posterior_regime=regime,reused_exact_frozen_posterior=True))
    return dict(passed=True,production_cases_promoted=0,posterior_smoother_calls=0,confirmation_used=False,
        preserved_KKT_relative_tolerance=1e-7,lasso_max_iterations=500000,native_M_x=cfg['M_x'],native_M_y=cfg['M_y'],
        posterior_checks=posterior_checks,solver_checks=checks,
        failed_problem_regression=dict(case=key,target_zero_based=target,fraction=.5,old_iterations=int(iterations),old_KKT=old_kkt,
            corrected=result['row'],warm_continuation=continuation['row'],initial_source='original accepted fraction1.0 path checkpoint'),
        original_posteriors_recomputed=0,completed_estimates_recomputed=0)
