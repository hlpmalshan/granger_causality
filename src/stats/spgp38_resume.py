"""Explicit LGC-only protocol revision: reuse validated fits without refitting."""
import json
from pathlib import Path
import numpy as np
from src.stats.spgp38_support import PREVIOUS_ROOT,config_at
from src.stats.gp_moment_meg_support import file_hash
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.qshrink38_io import unit,atomic_json
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.utils.opt38_io import save_checkpoint,flush_checkpoint
from src.stats.spgp38_lgc_status import mark_skipped

REVISION_KEYS={'implementation_hashes','historical_input_manifest_SHA256','protocol_revision','previous_38f_digest',
               'lgc_enabled','lgc_used_in_gates','progress_total','confirmation_gate','criteria'}
MODEL_SOURCES=('src/ssm/spgp38_model.py','src/stats/spgp38_data.py','src/stats/spgp38_metrics.py',
               'src/stats/spgp38_coverage.py')
FIT_ARRAYS=('A','B','Theta','Q','alpha','smoothed_mean','native_A_row_covariances','gc_energy')


def compatible(old,new):
    if new.get('lgc_enabled') is not False or new.get('lgc_used_in_gates') is not False:
        raise ValueError('Migration is restricted to the authorized no-LGC protocol')
    if {k:v for k,v in old.items() if k not in REVISION_KEYS}!={k:v for k,v in new.items() if k not in REVISION_KEYS}:
        raise ValueError('Estimator/numerical configuration differs; cannot reuse old fits')
    previous={k:v for k,v in old['criteria'].items() if not k.startswith('LGC_')}
    if previous!=new['criteria']:
        raise ValueError('A non-LGC scientific gate changed')
    for path in MODEL_SOURCES:
        if old['implementation_hashes'][path]!=new['implementation_hashes'][path]:
            raise ValueError('Estimator, data or native metric implementation changed: '+path)
    # All pre-38F algorithms and numerical utilities must remain identical.
    for path,sha in old['implementation_hashes'].items():
        if path.startswith('src/') and not Path(path).name.startswith('spgp38_'):
            if new['implementation_hashes'].get(path)!=sha:
                raise ValueError('Inherited numerical source changed: '+path)


def import_completed(root,cfg,digest,source=PREVIOUS_ROOT):
    source=Path(source); old=config_at(source); prior=configuration_digest(old)
    compatible(old,cfg)
    imported=[]; fit_count=0; checkpoint_count=0
    for path in sorted((source/'artifacts').glob('*.pkl')):
        name=path.stem
        if name.startswith('LC_'):
            continue
        before=file_hash(path); original=unit(source,prior,name)
        if name.startswith(('B_','D_','T_')) and not original.get('completed',False):
            continue
        def calculate(original=original,name=name):
            value=dict(original)
            if name.startswith(('B_','D_','T_')):
                value['row']=dict(original['row'])
                mark_skipped(value,previous=True)
                value['row'].update(original_runtime_seconds=original['row'].get('runtime_seconds',0.),
                    runtime_seconds=0.,reused=True,original_configuration_digest=prior)
                value['reuse_source']=str(source)
            elif name.startswith('O_'):
                value['row']=dict(original['row'],LGC_status='PREVIOUS_DIAGNOSTIC_ONLY',LGC_used_in_gates=False)
            return value
        value=unit(root,digest,name,calculate)
        if name.startswith(('B_','D_','T_')):
            fit_count+=1
            for field in FIT_ARRAYS:
                np.testing.assert_array_equal(value[field],original[field],err_msg='Reused fit array changed: '+name+'/'+field)
            cost=json.loads((source/'logs'/(name+'_cost.json')).read_text())
            atomic_json(dict(cost,configuration_digest=digest,wall_seconds=0.,CPU_seconds=0.,
                original_wall_seconds=cost['wall_seconds'],resource_status='REUSED_UNCHANGED_ESTIMATOR_NO_LGC_REVISION',
                reference_root=str(source),reference_SHA256=before),root/'logs'/(name+'_cost.json'))
            pointer=source/'checkpoints'/(name+'.pkl.model.json')
            if pointer.exists():
                destination=root/'checkpoints'/pointer.name
                if not destination.exists():
                    model=load_model(source/'checkpoints'/(name+'.pkl'),prior)
                    save_checkpoint(model,root/'_cache',root,digest,name); flush_checkpoint(root/'_cache',root,digest,name)
                model=load_model(root/'checkpoints'/(name+'.pkl'),digest)
                for field,attribute in (('A','A_mean_matrices_'),('B','B_matrices'),('Theta','Theta_'),('Q','Q'),
                    ('alpha','alpha_mean_'),('smoothed_mean','smoothed_state_mean_'),('native_A_row_covariances','A_row_covariances_')):
                    np.testing.assert_array_equal(value[field],getattr(model,attribute),err_msg='Migrated checkpoint differs: '+name+'/'+field)
                checkpoint_count+=1
        if file_hash(path)!=before:
            raise ValueError('Original artifact changed during reuse: '+str(path))
        imported.append(dict(name=name,source_SHA256=before,destination_SHA256=file_hash(root/'artifacts'/(name+'.pkl'))))
    record=dict(passed=True,source=str(source),source_configuration_digest=prior,configuration_digest=digest,
        change='LGC computation disabled and all LGC gates removed by user; estimator and other gates unchanged',
        reused_fits=fit_count,reused_checkpoints=checkpoint_count,bitwise_fit_array_equivalence=True,
        original_results_preserved=True,artifacts=imported)
    atomic_json(record,root/'protocol_revision_reuse.json')
    return record
