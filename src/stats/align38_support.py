"""38Q frozen state lineage, implementation audit and reproducible settings."""
from src.utils.align38_environment import configure,ROOT,PROOT,OROOT,PARENTS
configure()
import copy
import json
from pathlib import Path
import numpy as np
from src.stats.gp_moment_meg_support import file_hash
from src.utils.qshrink38_io import unit,atomic_json,atomic_csv
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.ssm.geom38_map import Layout,valid
from src.ssm.plik38_likelihood import innovations,B,features
from src.ssm.align38_model import initial_distribution


def cases():
    return [dict(scope=scope,alpha=alpha,start_label='S2_TRUTH',network_seed=370102,replicate=1,rho_u=0.,target=15,source=0,T=1000)
            for scope in ('38P_FINAL','38O_1600') for alpha in (0.,1.)]


def key(item):return item['scope']+'_a'+str(int(item['alpha']))


def snapshot(root):
    root=Path(root)
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):(root/folder).mkdir(parents=True,exist_ok=True)
    file=root/'historical_file_inventory.json'
    if not file.exists():
        inventories={}
        for label,parent in PARENTS.items():
            inventories[label]={str(p.relative_to(parent)):dict(size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)
                for p in parent.rglob('*') if p.is_file() and p.name!='_RUNNING.lock'}
        atomic_json(inventories,file)
    verify_parents(root)


def verify_parents(root):
    saved=json.loads((Path(root)/'historical_file_inventory.json').read_text())
    for label,parent in PARENTS.items():
        actual={str(p.relative_to(parent)):dict(size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)
                for p in parent.rglob('*') if p.is_file() and p.name!='_RUNNING.lock'}
        if actual!=saved[label]:raise ValueError(label+' historical file inventory/metadata changed')
    manifest=Path(root)/'state_manifest.json'
    if manifest.exists():
        for record in json.loads(manifest.read_text())['source_files']:
            if file_hash(record['path'])!=record['SHA256']:raise ValueError('Historical input content changed')


def configuration(root,smoke=False):
    parent=json.loads((PROOT/'experiment_config.json').read_text())
    own=[p for folder in ('src','experiments','tests','docs') for p in Path(folder).rglob('*')
        if p.is_file() and p.suffix in ('.py','.md') and (p.name.startswith(('align38_','test_align38_')) or p.name=='experiment_38q_em_likelihood_alignment_audit.py')]
    return dict(experiment='38Q_EM_observed_likelihood_alignment_audit',cases=cases(),direction_seed=3801600,
        random_directions=6,score_steps=[3e-4,1e-4,3e-5],score_tolerance=1e-4,fd_stability_tolerance=1e-4,
        direction_coordinates='Unit seeded directions in row A/sqrt(q_i), row Theta/sqrt(q_i), and relative diagonal Q; fixed baseline scaling, no physical renormalization',
        analytic_auxiliary_tolerance=1e-6,analytic_validation_steps=[1e-4,3e-5],initial_A_score_tolerance=1e-10,transition_FOC_tolerance=1e-8,
        endpoint_threshold=2.,state_likelihood_tolerance=1e-8,include_aligned_smoke=smoke,aligned_smoke_sweeps=20,
        aligned_smoke_reference='REF_IND',aligned_smoke_jitter='NO_JITTER',primary_fixed_initial_comparisons='NO_JITTER',
        interpretation='Saved-nuisance-state audit, not converged profile optima; 38O is robustness only; S0 disabled',
        workers=1,inner_threads=1,limits=parent['limits'],aggregate_RAM_limit_bytes=parent['aggregate_RAM_limit_bytes'],
        parent_digest=configuration_digest(parent),O_digest=configuration_digest(json.loads((OROOT/'experiment_config.json').read_text())),
        implementation_hashes={**parent['implementation_hashes'],**{p.as_posix():file_hash(p) for p in own}},dependency_hashes=parent['dependency_hashes'])


def audit(root,cfg):
    sources={p:file_hash(p) for p in ('src/ssm/plik38_likelihood.py','src/ssm/plik38_profile.py','src/ssm/restart38_kalman.py','src/ssm/bq38_moments.py')}
    record=dict(initial_depends_on_A=False,initial_depends_on_Theta_B=True,initial_depends_on_Q=True,
        initial_term_in_Mstep=False,historical_jitter_present=True,objectives_already_aligned=False,
        initial_mean='[Theta_flat phi[0], zeros((p-1)*Mx)]',initial_covariance='10 I_(p*Mx) + diag_block(Q,0)',
        latent_initial_definition='Full p*Mx augmented companion state at observation t=0',
        transition_indices='t=1,...,999; N_eff=999',observation_indices='t=0,...,999',
        Mstep='Exact joint conditional regression of free A/Theta and diagonal residual Q for transition-only auxiliary; fixed tested edge',
        jitter='S = rawS + 1e-10 trace(rawS)/My I on nominal branch; historical Joseph correction uses unjittered R',
        Fisher_identity_note='Exact for the no-jitter generative model; historical numerical convention must pass the requested tolerance, not assumed exact',source_SHA256=sources)
    atomic_json(record,Path(root)/'implementation_audit.json')
    text='''# 38Q objective definitions

At t=0 the augmented state z0 has mean [Theta phi0;0] and covariance
10 I + diag_block(Q,0). A does not enter that distribution. The historical
likelihood evaluates all observations t=0..999. The historical posterior
moments and M-step use only transitions t=1..999 (999 transitions).

Q_init = -1/2 sum_j [log(2 pi V_j) + (P_s,0[j,j] + (mu_s,0[j]-m0[j])^2)/V_j],
where V=[10+diag(Q);10,...,10]. Q_trans = -N/2 sum_i [log(2 pi q_i)+E[r_i^2]/q_i].
The posterior is frozen when differentiating these auxiliary objectives.
Q_full is their sum, plus observation terms independent of the optimized parameters.

The nominal innovation covariance includes trace-scaled jitter. The filtered
covariance retains the historical Joseph-equivalent correction -K jitter K'.
Thus Fisher's identity is checked numerically against the historical likelihood;
it is not assumed exact under this numerical convention. A failed score gate
stops interpretation, even if a no-jitter model might pass.

REF_IND and REF_TRUE freeze the same complete augmented initial distribution
for both endpoints. Delta_fix_IND and Delta_fix_TRUE denote NO_JITTER values
so that their difference from Delta_nojitter_full isolates the initial-definition
change. Their HISTORICAL_JITTER versions are also saved. No-jitter Cholesky
failure is reported as unavailable; no replacement regularization is added.

All endpoint comparisons use saved nuisance parameters, including nonstationary
38P states. They are not converged profile likelihood comparisons. Optional
aligned-map smoke uses REF_IND and NO_JITTER for exactly20 ordinary sweeps,
with the original stability/monotonicity safeguard. It never requires convergence.
'''
    (Path(root)/'objective_definition.md').write_text(text,encoding='utf8')
    return record


def initialize(root,cfg):
    root=Path(root);path=root/'experiment_config.json'
    if path.exists() and json.loads(path.read_text())!=cfg:raise ValueError('38Q frozen configuration changed; saved work preserved')
    atomic_json(cfg,path);audit(root,cfg);return configuration_digest(cfg)


def import_states(root,cfg,digest):
    root=Path(root);manifest=root/'state_manifest.json'
    if manifest.exists():
        saved=json.loads(manifest.read_text())
        if saved['configuration_digest']!=digest:raise ValueError('38Q imported-state digest changed')
        for item in cases():
            if unit(root,digest,'STATE_'+key(item)) is None:raise ValueError('Missing imported audit state')
        return
    bundle=unit(PROOT,cfg['parent_digest'],'DATA');unit(root,digest,'DATA',lambda:bundle)
    data,anchor=bundle['data'],bundle['anchor'];rows=[];paths=[PROOT/'artifacts'/'DATA.pkl',PROOT/'experiment_config.json',OROOT/'experiment_config.json']
    if data['A'].shape!=(5,20,20) or data['y'].shape!=(1000,40) or len(data['u'])!=1000:
        raise ValueError('38Q frozen data dimensions changed')
    for item in cases():
        suffix=f"MISSED_a{int(item['alpha']*1000):04d}_S2_TRUTH"
        if item['scope']=='38P_FINAL':
            saved=unit(PROOT,cfg['parent_digest'],'ACC_'+suffix);param=saved['param'];ll=saved['summary']['observed_loglik']
            pointer=PROOT/'checkpoints'/('ACC_'+suffix)/'state.pkl';state=load_model(pointer,cfg['parent_digest'])
            layout=Layout(param,15,0)
            if not np.array_equal(layout.pack(param),state.x) or state.ll!=ll or not state.finished:raise ValueError('38P final state mismatch')
            if state.identity['item']!=saved['item'] or state.identity['budget']!=250:raise ValueError('38P source identity mismatch')
            stationary=saved['summary']['stationary'];count=state.used
            paths.append(PROOT/'artifacts'/('ACC_'+suffix+'.pkl'))
        else:
            saved=unit(OROOT,cfg['O_digest'],'CONT_'+suffix);param=saved['state'].param;ll=saved['state'].observed_loglik
            pointer=OROOT/'checkpoints'/('CONT_'+suffix)/'model.pkl';state=load_model(pointer,cfg['O_digest'])
            if len(state.history_)!=1600 or state.observed_loglik!=ll:raise ValueError('38O iteration1600 mismatch')
            if any(not np.array_equal(param[k],state.param[k]) for k in param):raise ValueError('38O parameter mismatch')
            stationary=state.converged;count=1600;paths.append(OROOT/'artifacts'/('CONT_'+suffix+'.pkl'))
        expected={k:v for k,v in item.items() if k!='scope'}
        expected['edge_kind']='MISSED'
        if state.identity['item']!=expected:raise ValueError('38Q source case identity mismatch')
        layout=Layout(param,15,0);fixed=anchor['A'][:,15,0]+item['alpha']*(data['A'][:,15,0]-anchor['A'][:,15,0])
        okay,metadata=valid(param,layout,fixed);replayed=innovations(data,param)
        if not okay or abs(replayed-ll)>1e-8:raise ValueError('Historical audit-state likelihood/constraint validation failed')
        rows.append(dict(item,source_counter=count,stationary=stationary,observed_loglik=ll,recomputed_loglik=replayed,likelihood_error=abs(replayed-ll),passed=True,**metadata))
        unit(root,digest,'STATE_'+key(item),lambda:dict(item=item,param=copy.deepcopy(param),observed_loglik=ll,stationary=stationary))
        record=json.loads(pointer.with_suffix('.pkl.model.json').read_text());paths.extend([pointer.with_suffix('.pkl.model.json'),pointer.parent/record['state_file']])
    phi=features(data);truth=dict(A=data['A'],Theta=data['Theta_true'],Q=data['Q'])
    unit(root,digest,'FIXED_REFERENCES',lambda:dict(REF_IND=initial_distribution(anchor,phi),REF_TRUE=initial_distribution(truth,phi)))
    atomic_csv(rows,root/'state_validation.csv')
    atomic_json(dict(configuration_digest=digest,all_passed=True,source_files=[dict(path=str(p),SHA256=file_hash(p)) for p in paths]),manifest)
