"""Short native checks; no triage or confirmation outcome is used for tuning."""
from src.utils.spgp38_environment import configure
configure()
import io
import json
import unittest
import sys
from contextlib import nullcontext
from unittest.mock import patch
import numpy as np
from src.stats.spgp38_support import *
from src.stats.spgp38_data import dataset
from src.stats.spgp38_workflow import spec_for
from src.stats.spgp38_execution import Executor
from src.utils.qshrink38_io import unit,atomic_json
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.utils.opt38_io import save_checkpoint,flush_checkpoint


def reuse_report_only_anchor(root,draft,cfg,digest,name):
    """Before protocol freeze, retain an exact native check after report-only edits."""
    if unit(draft,digest,name) is not None:
        return
    for previous in sorted((root/'_checks').iterdir()):
        request=previous/'_cache/logs'/(name+'_request.json')
        if previous==draft or not request.exists():
            continue
        job=json.loads(request.read_text()); old=job['config']; prior=job['digest']
        if {k:v for k,v in old.items() if k!='implementation_hashes'}!={k:v for k,v in cfg.items() if k!='implementation_hashes'}:
            continue
        changed={p for p in set(old['implementation_hashes'])|set(cfg['implementation_hashes'])
            if old['implementation_hashes'].get(p)!=cfg['implementation_hashes'].get(p)}
        if not changed or not all(p in ('src/stats/spgp38_reporting.py','src/stats/spgp38_validation.py') or p.startswith('docs/spgp38_') or p.startswith('tests/test_spgp38_') for p in changed):
            continue
        value=unit(previous,prior,name)
        cost=previous/'logs'/(name+'_cost.json')
        completed_smoke=bool(value is not None and job['spec'].get('preflight_step_limit')==10
            and value['row']['iterations']==10 and job['spec']['kind']=='STAGED')
        if value is None or not cost.exists() or not (value['completed'] or completed_smoke):
            continue
        model=load_model(previous/'checkpoints'/(name+'.pkl'),prior)
        save_checkpoint(model,draft/'_cache',draft,digest,name); flush_checkpoint(draft/'_cache',draft,digest,name)
        atomic_json(dict(json.loads(cost.read_text()),configuration_digest=digest,wall_seconds=0.,CPU_seconds=0.,
            resource_status='REUSED_NATIVE_PREFLIGHT_REPORT_ONLY_CHANGE',reference_root=str(previous)),draft/'logs'/(name+'_cost.json'))
        unit(draft,digest,name,lambda:value)
        unit(draft,digest,'S_'+job['spec']['case_key'],lambda:unit(previous,prior,'S_'+job['spec']['case_key']))
        atomic_json(dict(source=str(previous),prior_configuration_digest=prior,configuration_digest=digest,
            changed_files=sorted(changed),numerical_configuration_identical=True,estimator_and_LGC_source_identical=True),draft/'report_only_anchor_reuse.json')
        return


def validate(root,cfg,digest,progress):
    draft=root/'_checks'/digest[:10]
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):
        (draft/folder).mkdir(parents=True,exist_ok=True)
    if (draft/'passed.json').exists():
        copy_summaries(root,draft); return
    progress.set('38F unit gates: screen, stages, resume, disabled LGC and indirect GC')
    loader=unittest.TestLoader(); stream=io.StringIO()
    suites=[loader.discover('tests',pattern=p) for p in ('test_spgp38_*.py','test_intg38_model.py','test_trfb38_*.py','test_qshrink38_model.py')]
    legacy=sys.modules.get('test_trfb38_pipeline'); context=nullcontext()
    if legacy is not None and not (legacy.PARENT/'frozen_screen_rule.json').exists():
        context=patch.object(legacy,'PARENT',CROOT)
        atomic_json(dict(test='test_trfb38_pipeline',replacement=str(CROOT),reason='same frozen read-only TRF fixture'),draft/'fixture_path_override.json')
    with context:
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.TestSuite(suites))
    configure(); (draft/'unittest.log').write_text(stream.getvalue(),encoding='utf8')
    atomic_json(dict(passed=result.wasSuccessful(),tests=result.testsRun,failures=len(result.failures),errors=len(result.errors)),draft/'unit_test_summary.json')
    if not result.wasSuccessful():
        raise RuntimeError('38F tests failed: '+str(draft/'unittest.log'))
    for rho in (0.,.95):
        a=dataset(draft,digest,370100,0,rho,cfg); b=dataset(draft,digest,370100,1,rho,cfg)
        for name in ('A','B','Theta_true','C','Q','R','u','x','input_prehistory'):
            np.testing.assert_array_equal(a['data'][name],b['data'][name])
        if np.array_equal(a['data']['y'],b['data']['y']):
            raise AssertionError('Observation replicates incorrectly share measurement noise')
    atomic_json(dict(passed=True,development_simulator='unchanged 38B matched + 38C endpoint generator',
        common_latent_and_input_replicates=True,independent_observation_noise=True,matched_rho095_bitwise=True),draft/'data_integrity.json')
    atomic_json(json.loads((EROOT/'frozen_screen_rule.json').read_text()),draft/'frozen_screen_rule.json')
    n,rep,rho=370106,0,0.; k=key(n,rep,rho)
    unit(draft,digest,'DATA_'+k,lambda:read_parent(CROOT,'DATA_'+k))
    executor=Executor(draft,draft/'_cache',cfg,digest,cfg['solver'],1,progress)
    try:
        name,spec=spec_for(n,rep,rho,M0); spec['kind']='SCREEN_CHECK'
        reuse_report_only_anchor(root,draft,cfg,digest,name)
        progress.set('native IND anchor identity and frozen support; LGC skipped')
        anchor,_=executor.run(name,spec)
        expected=read_parent(CROOT,'C_'+k+'_LATENT_fit')
        for field in ('A','B','Theta','Q','alpha','smoothed_mean'):
            np.testing.assert_array_equal(anchor[field],expected[field])
        support=unit(draft,digest,'S_'+k)['support']
        if not np.diag(support['retained']).all() or max(support['support_sizes'])>16:
            raise AssertionError('Frozen union support packing failed')
        atomic_json(dict(passed=True,arrays_bitwise_equal=True,truth_used_in_selection=False,
            LGC_status=anchor['row']['LGC_status'],LGC_used_in_gates=False),draft/'baseline_support_equivalence.json')
        name,spec=spec_for(n,rep,rho,M2,.5); spec['preflight_step_limit']=10
        reuse_report_only_anchor(root,draft,cfg,digest,name)
        progress.set('native 10-iteration A-only sparse tempered smoke; no eta selection')
        value,_=executor.run(name,spec)
        np.testing.assert_array_equal(value['B'],anchor['B']); np.testing.assert_array_equal(value['Q'],anchor['Q'])
        np.testing.assert_array_equal(value['A'][:,~support['retained']],0.)
        row=value['row']
        if not row['native_covariance_finite'] or row['Q_min']<=0 or row['final_radius']>=1 or not row['GC_spectra_finite']:
            raise AssertionError('Native staged smoke failed')
        atomic_json(dict(passed=True,eta=.5,iterations=row['iterations'],stage='A_ONLY',B_fixed_bitwise=True,Q_fixed_bitwise=True,
            excluded_A_exactly_zero=True,final_radius=row['final_radius'],native_covariance_finite=True,
            GC_finite=True,LGC_status=row['LGC_status'],LGC_used_in_gates=False,not_a_completed_production_fit=True),draft/'native_smoke.json')
    finally:
        executor.close()
    verify_history(root)
    atomic_json(dict(passed=True,configuration_digest=digest,confirmation_used_for_tuning=False,
        production_fits_promoted=0),draft/'passed.json')
    copy_summaries(root,draft)


def copy_summaries(root,draft):
    for name in ('unit_test_summary.json','data_integrity.json','baseline_support_equivalence.json','native_smoke.json'):
        atomic_json(json.loads((draft/name).read_text()),root/'stage_1_validation'/name)
