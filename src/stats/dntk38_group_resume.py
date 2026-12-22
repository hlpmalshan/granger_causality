"""Second explicit solver-only revision, preserving both earlier artifact digests."""
import json
import pickle
import shutil
from pathlib import Path
from src.stats.gp_moment_meg_support import file_hash,filesystem_path
from src.utils.qshrink38_io import atomic_json
from src.utils.edge_uq_experiment_support import configuration_digest

SNAPSHOT='group_kkt_resume_snapshot.json'
CHANGED={'src/varx/dntk38_solvers.py','src/varx/dntk38_lasso.py','src/stats/dntk38_support.py',
    'src/stats/dntk38_resume.py','src/utils/dntk38_io.py','src/varx/dntk38_path.py','src/stats/dntk38_case.py',
    'src/stats/dntk38_reporting.py','src/stats/dntk38_figures.py','src/stats/dntk38_worker.py','src/stats/dntk38_validation.py',
    'experiments/experiment_38k_frozen_posterior_dantzig.py','docs/dntk38_implementation.md'}


def snapshot(root):
    root=Path(root)
    if (root/SNAPSHOT).exists():
        return json.loads((root/SNAPSHOT).read_text())
    old=json.loads((root/'experiment_config.json').read_text()); digest=configuration_digest(old)
    archive=root/'revisions'/('group_kkt_'+digest[:12]); (archive/'sources').mkdir(parents=True,exist_ok=True)
    for p,sha in old['implementation_hashes'].items():
        if Path(p).name.startswith(('dntk38_','test_dntk38_')) or Path(p).name=='experiment_38k_frozen_posterior_dantzig.py':
            if file_hash(p)!=sha:
                raise ValueError('Archive the original stopped source before editing: '+p)
            shutil.copy2(p,archive/'sources'/Path(p).name)
    for name in ('experiment_config.json','implementation_manifest.json','implementation_validation.json','terminal_status.json',
        'progress_status.json','kkt_resume_authorization.json','kkt_resume_snapshot.json','posterior_replay_gate.json'):
        shutil.copy2(root/name,archive/name)
    previous=json.loads((root/'kkt_resume_authorization.json').read_text()); allowed={digest,previous['legacy_digest']}
    artifacts={}; checkpoints={}; clocks={}; compressed={}
    for p in sorted((root/'artifacts').glob('*.pkl')):
        sha=file_hash(p)
        if json.loads(p.with_suffix('.sha256.json').read_text())['SHA256']!=sha:
            raise ValueError('Stopped artifact checksum failed: '+p.name)
        with filesystem_path(p).open('rb') as stream:
            payload=pickle.load(stream)
        if payload['configuration_digest'] not in allowed:
            raise ValueError('Unexpected legacy digest')
        artifacts[p.stem]=dict(SHA256=sha,digest=payload['configuration_digest'])
    for folder in sorted((root/'checkpoints').glob('RW_*')):
        candidates=[folder/('resume_'+digest[:12]+'.pkl.model.json'),folder/'path.pkl.model.json']
        pointer=next((p for p in candidates if p.exists()),None)
        if pointer is None:
            continue
        rec=json.loads(pointer.read_text())
        if rec['configuration_digest'] not in allowed or file_hash(folder/rec['state_file'])!=rec['state_SHA256']:
            raise ValueError('Stopped path checksum failed')
        checkpoints[folder.name]=dict(pointer_SHA256=file_hash(pointer),state_file=rec['state_file'],state_SHA256=rec['state_SHA256'],
            digest=rec['configuration_digest'],logical_name=pointer.name.removesuffix('.model.json'))
    for p in (root/'logs').glob('*_clock.json'):
        clocks[p.name]=file_hash(p)
    for p in (root/'artifacts').glob('*.npz.json'):
        rec=json.loads(p.read_text())
        if file_hash(p.parent/rec['file'])!=rec['SHA256']:
            raise ValueError('Compressed posterior integrity failed')
        compressed[p.name]=dict(pointer_SHA256=file_hash(p),**rec)
    counts={prefix:sum(n.startswith(prefix) for n in artifacts) for prefix in ('POST_','FIT_','RW_')}
    if counts['POST_']!=54 or counts['FIT_']!=6:
        raise ValueError('Expected54 posteriors,6 comparisons,30 estimates before this correction')
    result=dict(legacy_digest=digest,archive=str(archive),artifacts=artifacts,checkpoints=checkpoints,clocks=clocks,compressed=compressed,
        completed_posteriors=54,completed_comparisons=6,completed_estimates=30,completed_target_methods=counts['RW_'],
        old_config_SHA256=file_hash(archive/'experiment_config.json'),allowed_legacy_digests=sorted(allowed))
    atomic_json(result,root/SNAPSHOT); return result


def audit_group_certificates(root):
    """Read-only audit of saved solutions, not a refit or reselection."""
    import numpy as np
    from src.utils.dntk38_io import unit
    from src.varx.dntk38_profile import profile
    from src.varx.dntk38_group import group_kkt
    root=Path(root); old=json.loads((root/'experiment_config.json').read_text()); digest=configuration_digest(old)
    result=[]
    for p in sorted((root/'artifacts').glob('RW_*2.pkl')):
        row=unit(root,digest,p.stem); identity=row['identity']; regime=identity['regime']; code={'TRUE_POST':'T','IND_POST':'I','POST_38F':'F'}[regime]
        key=p.stem.removeprefix('RW_').rsplit('_',1)[0]; post=unit(root,digest,'POST_'+key+'_'+code)
        problem=profile(post['G'],post['H'][:,identity['target']],identity['target'],5,20)
        for point in row['path']['points']:
            residual,active,inactive,epsilon=group_kkt(problem['Gs'],problem['hs'],point['theta'],problem['groups'],point['regularization'])
            result.append(dict(name=p.stem,fraction=point['fraction'],KKT=residual,old_KKT=point['row'].get('KKT_residual',0.),
                active=active,inactive=inactive,epsilon=epsilon,passed=residual<=1e-7))
    return result


def revision(root):
    root=Path(root)
    if not (root/SNAPSHOT).exists():
        return None
    data=json.loads((root/SNAPSHOT).read_text())
    return dict(kind='GROUP_LASSO_KKT_STOP_V3',legacy_digest=data['legacy_digest'],snapshot_SHA256=file_hash(root/SNAPSHOT))


def authorize(root,cfg,digest):
    from src.stats.dntk38_resume import AUTHORIZATION,_legacy
    root=Path(root); data=json.loads((root/SNAPSHOT).read_text()); archive=Path(data['archive'])
    if file_hash(archive/'experiment_config.json')!=data['old_config_SHA256']:
        raise ValueError('Stopped configuration archive changed')
    old=json.loads((archive/'experiment_config.json').read_text())
    allowed={'implementation_hashes','execution_revision'}
    if {k:v for k,v in old.items() if k not in allowed}!={k:v for k,v in cfg.items() if k not in allowed}:
        raise ValueError('Group stop revision must preserve every frozen numerical/scientific option')
    if cfg['solver_options']['proximal_KKT_relative_tolerance']!=1e-7 or cfg['solver_options']['proximal_max_iterations']!=100000:
        raise ValueError('Frozen group KKT tolerance and higher existing cap must be retained')
    for p,sha in old['implementation_hashes'].items():
        if p not in CHANGED and cfg['implementation_hashes'].get(p)!=sha:
            raise ValueError('Unapproved scientific source change: '+p)
    for p in set(cfg['implementation_hashes'])-set(old['implementation_hashes']):
        if not Path(p).name.startswith(('dntk38_','test_dntk38_')):
            raise ValueError('Unapproved new implementation source')
    for name,record in data['artifacts'].items():
        if file_hash(root/'artifacts'/(name+'.pkl'))!=record['SHA256']:
            raise ValueError('Completed result was altered: '+name)
    for name,record in data['checkpoints'].items():
        folder=root/'checkpoints'/name
        if file_hash(folder/(record['logical_name']+'.model.json'))!=record['pointer_SHA256'] or file_hash(folder/record['state_file'])!=record['state_SHA256']:
            raise ValueError('Original path checkpoint was altered: '+name)
    value=dict(new_digest=digest,legacy_digest=data['legacy_digest'],snapshot_file=SNAPSHOT,snapshot_SHA256=file_hash(root/SNAPSHOT),
        completed_posteriors_preserved=54,completed_comparisons_preserved=6,completed_estimates_preserved=30,
        completed_target_methods_preserved=data['completed_target_methods'],legacy_bytes_preserved=True,
        authorized_change='Group Lasso joint stopping, exact active/inactive group KKT, diagnostic tracing; no scientific changes')
    previous=root/AUTHORIZATION
    if previous.exists():
        old_authorization=json.loads(previous.read_text())
        if old_authorization.get('snapshot_file')==SNAPSHOT and old_authorization!=value:
            raise ValueError('Group resume revision already frozen under a different implementation')
    atomic_json(value,previous); _legacy.cache_clear(); return value


def validate_and_repair(root,cfg,digest):
    import copy
    import numpy as np
    from src.utils.dntk38_io import unit,path_cache
    from src.stats.dntk38_resume import legacy_checkpoint,legacy_logical_name
    from src.utils.gp_nonvar_model_checkpoint import load_model
    from src.varx.dntk38_profile import profile
    from src.varx.dntk38_solvers import solve,maximum,proximal,GLASSO,support
    from src.varx.dntk38_group import group_kkt
    from src.ssm.em_varx_p_known_c_group_lasso_posterior_moments import _group_proximal_gradient_core
    from src.utils.dntk38_convergence import record,save_csv
    root=Path(root); key='370102r0_r000'; target=13; name=f'RW_{key}_T{target:02d}2'
    post=unit(root,digest,'POST_'+key+'_T'); problem=profile(post['G'],post['H'][:,target],target,5,20)
    source=legacy_checkpoint(root,digest,name)
    state=load_model(filesystem_path(root)/'checkpoints'/name/legacy_logical_name(root,digest,name),source)
    initial=state.values[float(.5).hex()]['theta'].copy(); G,h=problem['Gs'],problem['hs']; groups=problem['groups']; n=len(h)
    indices=np.stack(groups).astype(np.int64); sizes=np.full(len(groups),5,np.int64); L=float(np.linalg.eigvalsh(G)[-1]); penalty=.25*maximum(h,groups,GLASSO)
    def old_solve(cap):
        return _group_proximal_gradient_core(np.ascontiguousarray(G),np.ascontiguousarray(h),np.zeros(n),indices,sizes,
            penalty,initial.copy(),1/L,cap,1e-10)
    previous,iteration,success=old_solve(100000)
    proxy=float(np.max(abs(L*(previous-proximal(previous-(G@previous-h)/L,groups,penalty/L)))))
    if not success or iteration!=412 or not np.isclose(proxy,1.943431810265722e-7,rtol=1e-7,atol=1e-14):
        raise ValueError('Original412-iteration Group Lasso defect did not replay from its saved predecessor')
    previous_delta=float(np.max(abs(previous-old_solve(411)[0])))
    original_exact=group_kkt(G,h,previous,groups,penalty)[0]
    cache=path_cache(root,digest,name,state.identity)
    cache.save_initial(.25,dict(theta=previous,iteration_offset=412,old_proxy_KKT=proxy,original_exact_group_KKT=original_exact))
    def repair():
        value=solve(G,h,groups,GLASSO,penalty,cfg['solver_options'],previous)
        row=value['row']; continuation_iterations=row['iterations']; trace=[[412,previous_delta,original_exact]]
        trace.extend([[r[0]+412,r[1],r[2]] for r in row['convergence_trace']])
        row.update(previous_iterations=412,iteration_at_first_change_convergence=412,KKT_at_first_change_convergence=original_exact,
            final_iteration=412+continuation_iterations,extra_iterations_after_change_convergence=continuation_iterations,
            convergence_trace=trace,warm_start_source='reconstructed failed412-iteration vector from original checkpoint; same frozen G/h')
        return value
    repaired=cache(.25,repair)
    if repaired['row']['KKT_residual']>1e-7:
        raise ValueError('Repaired failed point did not satisfy exact group KKT')
    meta=dict(network_seed=370102,replicate=0,rho_u=0.,scope='DEV',posterior_regime='TRUE_POST')
    record(root,digest,meta,target,GLASSO,.25,repaired['row'])
    # User authorized exactly one previously accepted NON-SELECTED point to be
    # refined separately. Its accepted estimate and all selection decisions
    # must remain bitwise/structurally identical.
    old_name='RW_370100r1_r000_T012'; old_row=unit(root,digest,old_name); old_path=old_row['path']; old_problem=unit(root,digest,'POST_370100r1_r000_T')
    prof=profile(old_problem['G'],old_problem['H'][:,1],1,5,20)
    point=next(r for r in old_path['points'] if r['fraction']==.25)
    def qualify_old():
        new=solve(prof['Gs'],prof['hs'],prof['groups'],GLASSO,point['regularization'],cfg['solver_options'],point['theta'])
        modified=copy.deepcopy(old_path['points']); replacement=next(r for r in modified if r['fraction']==.25); replacement['theta']=new['theta']
        for relative in (1e-6,1e-5,1e-4):
            if not np.array_equal(support(point['theta'],prof['groups'],relative)[0],support(new['theta'],prof['groups'],relative)[0]):
                raise ValueError('Legacy point qualification changes support sensitivity; original output preserved')
        replacement['active'],replacement['support_epsilon']=support(new['theta'],prof['groups'])
        replacement['support_size']=int(replacement['active'].sum()); replacement['coefficient_norm']=float(np.linalg.norm(new['theta']))
        selected=min(modified,key=lambda r:(abs(r['support_size']-old_row['identity']['K']),-r['fraction'],r['coefficient_norm'],r['row']['solver_name']))
        scores=np.zeros(len(prof['groups']))
        for r in modified:
            scores[r['active']]=np.maximum(scores[r['active']],r['fraction'])
        if selected['fraction']!=old_path['selected']['fraction'] or not np.array_equal(selected['theta'],old_path['selected']['theta']) or not np.array_equal(scores,old_path['path_entry_score']):
            raise ValueError('Legacy qualification changes a completed estimate/path score; original output preserved')
        return dict(completed=True,original_name=old_name,fraction=.25,old_exact_KKT=group_kkt(prof['Gs'],prof['hs'],point['theta'],prof['groups'],point['regularization'])[0],
            repaired=new,selected_estimate_bitwise_unchanged=True,support_sensitivity_unchanged=True,path_scores_unchanged=True)
    qualification=unit(root,digest,'GROUP_LEGACY_POINT_QUALIFICATION',qualify_old)
    atomic_json(dict(passed=True,case=key,target_one_based=14,fraction=.25,old_iterations=412,old_proxy_KKT=proxy,old_exact_KKT=original_exact,
        repaired=repaired['row'],legacy_nonselected_point={k:v for k,v in qualification.items() if k!='repaired'},
        legacy_point_new_KKT=qualification['repaired']['row']['KKT_residual'],posterior_smoother_calls=0,
        completed_comparisons_recomputed=0,completed_estimates_recomputed=0,completed_posteriors_preserved=54,
        completed_comparisons_preserved=6,completed_estimates_preserved=30),root/'group_resume_validation.json')
    save_csv(root)
    return json.loads((root/'group_resume_validation.json').read_text())


def console(root,cfg,stream):
    root=Path(root); validation=json.loads((root/'group_resume_validation.json').read_text())
    text=f'''38K RESUME VALIDATION
Saved posterior replays:54/54
Saved completed comparisons:6
Saved completed estimates:30
Entrywise Lasso coefficient-change + KKT <=1e-7:ENABLED
Group Lasso coefficient-change + exact group KKT <=1e-7:ENABLED
Group Lasso max iterations:{cfg['solver_options']['proximal_max_iterations']} (existing frozen cap above5000)
Failed case warm start:370102/r0/rho0/TRUE_POST/target14/fraction0.25
Previous iterations:412; previous proximal KKT:{validation['old_proxy_KKT']:.9g}
Repaired exact group KKT:{validation['repaired']['KKT_residual']:.9g}
Scientific tolerances changed:FALSE
Regularization paths changed:FALSE
Posterior moments recomputed:FALSE
Completed checkpoints preserved:TRUE
RESUMING EXPERIMENT38K'''
    print('\n'+text,file=stream,flush=True)
