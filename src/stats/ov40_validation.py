"""40C bounded production-data preflight."""
import copy
import json
from pathlib import Path
import numpy as np
from src.stats.ov40_support import (ROOT, P40, DEV, CONF, HIST_C, FAILED, COMPLETED, LEGACY_DIGEST,
    historical, unit, atomic_json, atomic_csv, verify_parents, legacy_inventory, file_hash, jobs, name)
from src.stats.ov40_data import parameters,trials
from src.stats.ov40_execution import Executor
from src.stats.ov40_jobs import full_sweep,_group_proximal_gradient_core,fit
from src.stats.ov40_selection import choose,select_lambda
from src.ssm.ov40_innovations import score
from src.ssm.plik38_likelihood import innovations
from src.ssm.pm40_iteration import iterate
from src.ssm.pm40_group import candidate
from src.ssm.pm40_group import objective, groups
from src.ssm.pm40_moments import recurrent_statistics
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.ssm.pm40_moments import smooth,nuisance_update
from src.ssm.pm40_initialization import for_stage
from src.utils.edge_uq_experiment_support import configuration_digest

def rescue(root,cfg,guard=None,progress=None):
    manifest=legacy_inventory(ROOT)
    pointer=ROOT/'checkpoints'/f'{FAILED}.pkl.model.json'
    if file_hash(pointer)!=manifest['checkpoint_pointer_hash']:
        raise ValueError('Original failed checkpoint changed')
    failed=load_model(ROOT/'checkpoints'/f'{FAILED}.pkl',LEGACY_DIGEST)
    active=configuration_digest(cfg)
    numeric=cfg['numerical']
    records=[]
    def run(case,observed,param,post):
        if progress:
            progress(f'40C inner solver preflight: {case}')
        rows=[]
        updated,end,calls,reject=full_sweep(observed,param,post,'C',numeric,guard,
            lambda row:rows.append(dict(case=case,**row)))
        records.extend(rows)
        radius=float(var_companion_spectral_radius(updated['A']))
        accepted=[r for r in rows if r['accepted']]
        valid=bool(len(accepted)==20 and not reject and calls==2 and radius<.995 and np.isfinite(end['observed_loglik'])
            and all(np.isfinite(v).all() for v in updated.values())
            and all(r['finite_monotone'] and r['converged'] and r['pg_residual']<1e-6 and
                    r['relative_objective_change']<1e-10 and r['final_objective']<=r['initial_objective'] for r in rows))
        hardest=max(rows,key=lambda r:r['iterations'])
        return updated,dict(passed=valid,total_solves=len(rows),max_iterations=hardest['iterations'],
            hardest_row=hardest['target'],hardest_trust_doubling=hardest['trust_doublings'],
            hardest_pg_residual=hardest['pg_residual'],max_pg_residual=max(r['pg_residual'] for r in rows),
            max_relative_objective_change=max(r['relative_objective_change'] for r in rows),
            hardest_objective_decrease=hardest['initial_objective']-hardest['final_objective'],
            total_objective_decrease=sum(r['initial_objective']-r['final_objective'] for r in accepted),
            spectral_radius=radius),accepted
    failing=unit(ROOT,active,'TRIAL_370100_r095_train')[0]['observed']
    _,failed_result,_=run('failed_r095_sweep_0',failing,failed.param,failed.post)
    observed=unit(ROOT,active,'TRIAL_370100_r000_train')[0]['observed']
    param=unit(ROOT,active,f'{COMPLETED[0]}_S0000')['param']
    post=smooth(observed,param,guard)
    old_numeric=copy.deepcopy(numeric)
    old_numeric.pop('inner_rescue')
    old,old_end,_,_=full_sweep(observed,param,post,'C',old_numeric,guard)
    new,ref_result,accepted=run('completed_r000_sweep_0',observed,param,post)
    # Compare undamped row candidates on the same historical, fixed-posterior
    # objective. The end-to-end comparison additionally checks stable damping.
    old_candidate,old_rows=candidate(param,post['moments'],None,'C',old_numeric,guard)
    from src.ssm.ov40_group import candidate as robust_candidate
    new_candidate=robust_candidate(param,post['moments'],'C',numeric,guard)
    coeff=float(np.linalg.norm(new_candidate-old_candidate)/np.linalg.norm(old_candidate))
    S,H=recurrent_statistics(post['moments'],param['Theta'])
    N=post['moments']['N_eff']
    ridge=np.full(100,numeric['ridge_A'])
    old_rows_p=np.hstack(param['A'])
    def row_objectives(A):
        return [objective(row,S/N,H[i]/N,groups(5,20,i),ridge,numeric['lambda_fraction'],old_rows_p[i],
                     old_rows[i]['gamma'],N,param['Q'][i,i]) for i,row in enumerate(np.hstack(A))]
    old_j=np.array(row_objectives(old_candidate))
    new_j=np.array(row_objectives(new_candidate))
    objective_error=float(np.linalg.norm(new_j-old_j)/np.linalg.norm(old_j))
    ref_result.update(relative_coefficient_distance=coeff,relative_objective_difference=objective_error,
        maximum_row_relative_objective_difference=float(np.max(np.abs(new_j-old_j)/(1+np.abs(old_j)))),
        relative_accepted_A_distance=float(np.linalg.norm(new['A']-old['A'])/np.linalg.norm(old['A'])),
        same_trust_doublings=[r['trust_doublings'] for r in accepted]==[r['trust_doublings'] for r in old_rows])
    ref_result['agreement_passed']=bool(coeff<1e-5 and objective_error<1e-8 and ref_result['same_trust_doublings'])
    atomic_csv(records,root/'inner_solver_rescue_diagnostics.csv')
    return dict(passed=bool(failed_result['passed'] and ref_result['passed'] and ref_result['agreement_passed']),
        failed_case=failed_result,completed_reference=ref_result,production_started=False)

def native(root,cfg,digest,guard=None,progress=None):
    for seed in DEV+CONF:
        system=parameters(seed)
        assert system['A'].shape==(5,20,20) and system['C'].shape==(40,20)
        assert system['B'].shape==(21,20,1)
    try:
        trials(root,cfg,digest,370106,0.,'test')
    except ValueError:
        pass
    else:
        raise AssertionError('Test generation opened before freeze')
    assert not list((root/'artifacts').glob('*_test.pkl'))
    # The independent streams are checked without opening test observations.
    streams=set()
    for role in range(3):
        for i in range(1 if role==0 else 3):
            seeds=np.random.SeedSequence([cfg['trial_master_seed'],370102,0,role,i]).generate_state(3,dtype=np.uint64)
            assert len(set(map(int,seeds))-streams)==3
            streams.update(map(int,seeds))
    train=trials(root,cfg,digest,370102,0.,'train',guard)[0]
    val=trials(root,cfg,digest,370102,0.,'validation',guard)
    observations=[train]+val
    for key in ('A','B','C','R','Q'):
        assert len({t['manifest'][key+'_SHA256'] for t in observations})==1
    for key in ('u','x','y'):
        assert len({t['manifest'][key+'_SHA256'] for t in observations})==4
    observed=historical(P40,'OBSERVED')
    starts=historical(P40,'STARTS')
    param=for_stage(starts['starts'],'II',0)
    numeric=copy.deepcopy(cfg['numerical'])
    numeric.pop('inner_rescue')
    numeric['maximum_sweeps']['II']=1
    post=smooth(observed,param,guard)
    for arm in 'AC':
        new,end,calls,reject=full_sweep(observed,param,post,arm,numeric,guard)
        def solve(current,moments,target,method,guard):
            return candidate(current,moments,target,method,numeric,guard)
        expected=iterate(observed,param,dict(stage='II',arm=arm,start=0),numeric,root/'checkpoints'/f'{arm}_reference.pkl',
                         digest,solve,smooth,nuisance_update,guard)
        assert calls==2 and reject==0 and expected.smoother_calls==3
        for key in new:
            np.testing.assert_array_equal(new[key],expected.param[key])
        np.testing.assert_equal(end['observed_loglik'],expected.posterior['observed_loglik'])
    trial=val[0]['observed']
    reading=score(trial,param,guard=guard)
    direct=innovations(trial,param,guard=guard)
    assert abs(reading['loglik']-direct)<1e-8 and abs(reading['loglik']-smooth(trial,param,guard)['observed_loglik'])<1e-8
    good=dict(sweep=10,likelihood_mean=-1.,likelihood_se=.1,whiteness_mean=.5)
    rows=[good,dict(good,sweep=20,likelihood_mean=-.95,whiteness_mean=.7)]
    assert choose(rows,1e-12)[0]==good
    for selector in (lambda:choose([dict(good,A_AUPRC=1.)],1e-12),
                     lambda:select_lambda([dict(penalty=.003,selected=dict(good,A_AUPRC=1.))]*6,[.003],1e-12)):
        try:
            selector()
        except ValueError:
            pass
        else:
            raise AssertionError('Truth field entered selector')
    pilot=dict(cfg,sweeps=2,extension=3,stride=1)
    probe=fit(root,digest,pilot,dict(scope='DEV',seed=370102,rho=0.,arm='C',start=0,penalty=.003),guard,progress)
    assert probe['final'] in (2,3) and len(probe['summaries'])==probe['final']+1
    cache=getattr(_group_proximal_gradient_core,'_cache',None)
    assert cache is None or Path(cache.cache_path).resolve().is_relative_to((ROOT/'_cache/numba').resolve())
    return dict(passed=True,production_started=False,systems_checked=6,same_network_parameters=True,
        independent_streams=True,train_validation_hashes_distinct=True,baseline_one_step_exact=True,
        Arm_C_40B_one_step_exact=True,innovation_loglik_error=abs(reading['loglik']-direct),
        test_gate_verified=True,observable_checkpoint_and_lambda_schemas_verified=True,isolated_cache=True,
        pilot_checkpoint_count=len(probe['summaries']))

def validate(root,cfg,digest,progress):
    path=root/'preflight_validation.json'
    if legacy_inventory(root):
        return validate_rescue(root,cfg,digest,progress)
    if path.exists():
        previous=json.loads(path.read_text())
        if previous['configuration_digest']!=digest or not previous['passed']:
            raise ValueError('Frozen preflight identity mismatch')
        return
    draft=root/'_checks'/digest[:12]
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):
        (draft/folder).mkdir(parents=True,exist_ok=True)
    pilot=configuration_digest(dict(parent=digest,purpose='40C_PREFLIGHT'))
    unit(draft,pilot,'STARTS',lambda:unit(root,digest,'STARTS'))
    executor=Executor(draft,draft/'_cache',cfg,pilot,'PREFLIGHT',1,progress)
    try:
        record,_=executor.run('NATIVE_PREFLIGHT',dict(kind='PREFLIGHT',meta={}))
    finally:
        executor.close()
    verify_parents(root)
    atomic_json(dict(record,configuration_digest=digest,historical_inputs_unchanged=True),path)

def validate_rescue(root,cfg,digest,progress):
    path=root/'inner_solver_rescue_validation.json'
    if path.exists():
        record=json.loads(path.read_text())
        if record['configuration_digest']!=digest or not record['passed']:
            raise ValueError('40C rescue validation failed or does not match this revision')
        return record
    draft=root/'_checks'/digest[:12]
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):
        (draft/folder).mkdir(parents=True,exist_ok=True)
    pilot=configuration_digest(dict(parent=digest,purpose='40C_INNER_SOLVER_RESCUE'))
    executor=Executor(draft,draft/'_cache',cfg,pilot,'RESCUE_PREFLIGHT',1,progress)
    try:
        record,_=executor.run('RESCUE_PREFLIGHT',dict(kind='RESCUE',meta={}))
    finally:
        executor.close()
    for key in COMPLETED:
        if unit(root,digest,key) is None:
            raise ValueError(f'Completed fit lost during rescue: {key}')
    verify_parents(root)
    record.update(configuration_digest=digest,completed_fits_preserved=True,historical_inputs_unchanged=True)
    atomic_json(record,path)
    if not record['passed']:
        raise ValueError('40C rescue failed its numerical or historical agreement gate')
    return record
