"""Prospectively frozen 38M panels, lineage, defaults and immutable configuration."""
from src.utils.plik38_environment import configure,ROOT,CACHE
configure()
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.stats.pblk38_support import old,key,cases,meta as old_meta,KROOT
from src.stats.plik38_resume import unit
from src.stats.gp_moment_meg_support import file_hash,filesystem_path
from src.utils.qshrink38_io import atomic_json,atomic_csv
from src.utils.edge_uq_experiment_support import configuration_digest
from src.stats.plik38_geometry import GRID

LROOT=Path('results/experiment_38l_posterior_parameter_block_attribution').resolve()
FROOT=Path('results/experiment_38f_sparse_tempered_gp_varx_no_lgc').resolve()
LEVELS={0:'L0_FIXED',1:'L1_ROW_PROFILE',2:'L2_ROW_Q_PROFILE',3:'L3_FULL_NUISANCE_PROFILE',4:'COMPLETE'}
ID=('network_seed','replicate','rho_u','target','source')


class ImplementationFailure(RuntimeError):
    category='38M_IMPLEMENTATION_FAILURE'


class ReplayFailure(ImplementationFailure):
    category='38M_38L_REPLAY_FAILURE'


def ident(row):
    return tuple(row[k] for k in ID)


def case(row):
    return int(row['network_seed']),int(row['replicate']),float(row['rho_u'])


def edge_key(row):
    return key(*case(row))+f'_{row["edge_kind"]}_{int(row["target"]):02d}_{int(row["source"]):02d}'


def choose_stratified(rows,counts):
    ordered=sorted(rows,key=lambda r:(r['fixed_38L_loglik_delta'],ident(r)))
    groups=[list(x) for x in np.array_split(np.array(ordered,dtype=object),len(counts))]
    options=[list(itertools.combinations(g,n)) for g,n in zip(groups,counts)]
    def score(combination):
        chosen=[r for part in combination for r in part]
        return (-len({r['network_seed'] for r in chosen}),-len({r['rho_u'] for r in chosen}),
            -len({r['target'] for r in chosen}),tuple(sorted(ident(r) for r in chosen)))
    combination=min(itertools.product(*options),key=score)
    return [dict(row,severity_stratum=s) for s,part in enumerate(combination) for row in part]


def freeze_panels(root):
    path=Path(root)/'frozen_panels.json'
    if path.exists():
        return json.loads(path.read_text())
    manifest=json.loads((LROOT/'edge_intervention_manifest.json').read_text())
    response=pd.read_csv(LROOT/'missed_edge_response.csv'); rows=[]
    for item in manifest:
        if item['kind']!='MISSED':
            continue
        matching=response
        for name in ID:
            matching=matching[matching[name]==item[name]]
        delta=float(matching[matching.level==1].observed_loglik.iloc[0]-matching[matching.level==0].observed_loglik.iloc[0])
        k=key(*case(item)); data=old('DATA_'+k)['data']; ind=old('B_'+k); hard=old('HIST_'+k)['fits']['HARD_TGP_Q010_38F']
        i,j=item['target'],item['source']
        row={name:item[name] for name in ID}; control=item.get('control_source')
        row.update(edge_kind='MISSED',matched_missed_source=j,control_source=control,control_available=control is not None,
            fixed_38L_loglik_delta=delta,true_lag_vector=data['A'][:,i,j].tolist(),IND_lag_vector=ind['A'][:,i,j].tolist(),
            historical_38F_lag_vector=hard['A'][:,i,j].tolist(),true_group_norm=float(np.linalg.norm(data['A'][:,i,j])),IND_group_norm=float(np.linalg.norm(ind['A'][:,i,j])))
        rows.append(row)
    if len(rows)!=22:
        raise ImplementationFailure('38M requires the fixed22 historical missed instances')
    def control_for(row):
        control=int(row['control_source']); i=int(row['target']); k=key(*case(row))
        data=old('DATA_'+k)['data']; ind=old('B_'+k); hard=old('HIST_'+k)['fits']['HARD_TGP_Q010_38F']
        return dict(row,edge_kind='RETAINED',source=control,matched_missed_source=int(row['source']),
            selection_pair_38L_delta=row['fixed_38L_loglik_delta'],fixed_38L_loglik_delta=np.nan,
            true_lag_vector=data['A'][:,i,control].tolist(),IND_lag_vector=ind['A'][:,i,control].tolist(),
            historical_38F_lag_vector=hard['A'][:,i,control].tolist(),true_group_norm=float(np.linalg.norm(data['A'][:,i,control])),
            IND_group_norm=float(np.linalg.norm(ind['A'][:,i,control])))
    controls=[control_for(r) for r in rows if r['control_available']]
    selected=choose_stratified([r for r in rows if r['control_available']],[2,2,2])
    tselected=choose_stratified(selected,[1,1,1,1])
    result=dict(missed=rows,retained=controls,L3=selected+[control_for(r) for r in selected],
        T=tselected+[control_for(r) for r in tselected],selection_uses_38M_outcomes=False)
    atomic_json(result,path)
    for name,records in [('historical_missed_edge_panel',rows),('retained_control_panel',controls),
        ('level3_edge_panel',result['L3']),('T_sensitivity_edge_panel',result['T'])]:
        atomic_csv(records,Path(root)/(name+'.csv'))
    return result


def inventory(root=ROOT):
    root=Path(root)
    for folder in ('artifacts','checkpoints','logs','plots','resources','_cache/logs','_cache/resources'):
        (root/folder).mkdir(parents=True,exist_ok=True)
    if (root/'historical_input_hashes.json').exists():
        verify_history(root); validate_Q_structure(root); return freeze_panels(root)
    if not json.loads((LROOT/'progress_status.json').read_text())['complete']:
        raise ImplementationFailure('Completed38L required')
    parent=json.loads((LROOT/'experiment_config.json').read_text())
    sources={**parent['implementation_hashes'],**parent['dependency_hashes']}
    for name,sha in sources.items():
        if file_hash(name)!=sha:
            raise ImplementationFailure('Historical implementation changed: '+name)
    files=[LROOT/n for n in ('experiment_config.json','implementation_manifest.json','_COMPLETED.json',
        'edge_intervention_manifest.json','missed_edge_response.csv','retained_edge_response.csv')]
    files.extend((FROOT/'experiment_config.json',))
    files.append(KROOT/'experiment_config.json')
    auth=KROOT/'kkt_resume_authorization.json'
    if auth.exists():
        files.extend((auth,KROOT/json.loads(auth.read_text())['snapshot_file']))
    # Pin the exact read-only38K inputs used for models, histories and baselines.
    for c in cases():
        for name in ('DATA_','HIST_','B_','S_'):
            p=KROOT/'artifacts'/(name+key(*c)+'.pkl'); files.extend((p,p.with_suffix('.sha256.json')))
    atomic_json({str(p):file_hash(p) for p in sorted(set(files))},root/'historical_input_hashes.json')
    atomic_json(sources,root/'historical_source_hashes.json')
    validate_Q_structure(root); return freeze_panels(root)


def validate_Q_structure(root):
    from src.ssm.plik38_profile import diagonal
    baseline=json.loads((FROOT/'experiment_config.json').read_text())
    records=[dict(case_key=key(*c),diagonal=diagonal(old('B_'+key(*c))['Q'])) for c in cases()]
    expected='Q_FIX_010' in baseline.get('Q_rules',[])
    atomic_json(dict(historical_Q010_policy_verified=expected,cases=records,
        level2_requires_rederivation=not expected or not all(r['diagonal'] for r in records),
        profile_Q010_shrinkage_applied=False),Path(root)/'Q_structure_validation.json')


def verify_history(root=ROOT):
    for manifest in ('historical_input_hashes.json','historical_source_hashes.json'):
        for name,sha in json.loads((Path(root)/manifest).read_text()).items():
            if file_hash(name)!=sha:
                raise ImplementationFailure('Historical noninterference failed: '+name)
    atomic_json(dict(passed=True),Path(root)/'historical_noninterference.json')


def configuration(root=ROOT):
    previous=json.loads((LROOT/'experiment_config.json').read_text()); baseline=json.loads((FROOT/'experiment_config.json').read_text())
    files=[p for directory in ('src','experiments','tests','docs') for p in Path(directory).rglob('*') if p.is_file() and p.suffix in ('.py','.md') and
        (p.name.startswith(('plik38_','test_plik38_')) or p.name=='experiment_38m_profiled_edge_likelihood.py')]
    cfg=dict(experiment='38M_profiled_edge_likelihood',M_x=20,M_y=40,p=5,T=1000,grid=list(GRID),
        profile_max_iterations=100,convergence_likelihood=1e-7,consecutive_likelihood_iterations=3,convergence_parameter=1e-6,
        parameter_convergence='L1 free row coefficients; L2/L3 require both free coefficients and updated Q relative changes',
        likelihood_allowance_relative=1e-8,minimum_gamma=2**-12,stability_limit=.995,Q_floor=1e-8,
        profile_Q_shrinkage=False,baseline_Q_shrinkage='historical Q_FIX_010',
        complete_data_window='conditional on first p known latent states; T-p transitions; no invented latent prehistory',
        observed_moment_window='historical t=1..T-1; full companion moments and exact initial convention',
        replay_absolute_tolerance=1e-7,replay_retained_truth='new interpolation endpoint checked against38L engine; not a saved38L knockdown point',
        profile_names='LOCAL_PROFILE_LIKELIHOOD / BEST_MULTISTART_LOCAL_PROFILE; never global',
        multistart=['S0_IND','S2_TRUTH','S1_FORWARD','S1_REVERSE'],
        continuation='best converged neighboring candidate only; unavailable neighbor recorded; endpoints no duplicate fit',
        L1_start='IND independently at each alpha',L2_start='saved L1 best accepted iterate at same alpha',
        local_refinement=True,refinement_step=.125,refinement_rounds=1,
        classifications=dict(truth_alpha_min=.75,truth_loss_max=2,attenuation_alpha_max=.25,weak_width_min=.75,
            overlap_priority='broad weak identification first; do not call a broad truth-peaking profile strongly identified'),
        basin_likelihood_difference=2.,basin_nuisance_relative_difference=.05,basin_movement='at least one free A/B/Q block; relative norm divided by1+baseline norm',small_curvature_fraction=.10,
        most='strict majority of prospectively selected six L3 missed instances; unprofiled22 never counted as full-profile evidence',
        decision_precedence='unreliable when >=half incomplete; then strict-majority supported mechanisms; otherwise mixed',
        T_values=[500,1000,2000],prefix_tolerance=1e-12,independent_panel_seed_offset=10000000,
        T_baseline_policy='exact historical cold-start estimator/hyperparameters, convergence and extension gates; no truth tuning',
        baseline_configuration=baseline,workers=1,inner_threads=1,
        aggregate_RAM_limit_bytes=previous['aggregate_RAM_limit_bytes'],limits=previous['limits'],
        closed_branches=dict(FULL_DANTZIG_EM_RECOMMENDED=False,LYU_INFERENCE_EXTENSION_WORTH_DERIVING=False,
            NEW_SPARSE_OPTIMIZER_SEARCH=False,NOISE_AWARE_INDEPENDENT_YW_BRANCH='closed',LRVB_UQ_BRANCH='hold',SCALE_READY=False),
        frozen_panels_SHA256=file_hash(Path(root)/'frozen_panels.json'),
        historical_manifest_SHA256=file_hash(Path(root)/'historical_input_hashes.json'),
        implementation_hashes={**json.loads((Path(root)/'historical_source_hashes.json').read_text()),**{p.as_posix():file_hash(p) for p in sorted(files)}},
        dependency_hashes=previous['dependency_hashes'])
    from src.stats.plik38_resume import revision
    execution_revision=revision(root)
    if execution_revision is not None:
        cfg['execution_revision']=execution_revision
    return cfg


def initialize(cfg,root=ROOT):
    path=Path(root)/'experiment_config.json'; digest=configuration_digest(cfg)
    if path.exists() and json.loads(path.read_text())!=cfg:
        from src.stats.plik38_resume import authorize,KIND
        if cfg.get('execution_revision',{}).get('kind')!=KIND:
            raise ImplementationFailure('38M numerical/source configuration changed; saved work preserved')
        authorize(root,cfg,digest)
    atomic_json(cfg,path); atomic_json(dict(configuration_digest=digest,files=cfg['implementation_hashes']),Path(root)/'implementation_manifest.json')
    return digest


def metadata(item,T=1000,scope='PRIMARY'):
    return dict({name:item[name] for name in ID},edge_kind=item['edge_kind'],T=T,scope=scope,confirmation_opened=False)


def parameters(fit):
    return {name:np.array(fit[name],copy=True) for name in ('A','Theta','Q')}


def prepare_case(root,digest,item,T=1000):
    k=key(*case(item))
    unit(root,digest,'DATA_'+k,lambda:old('DATA_'+k))
    unit(root,digest,'IND_'+k,lambda:dict(completed=True,param=parameters(old('B_'+k)),converged=True))
    return k
