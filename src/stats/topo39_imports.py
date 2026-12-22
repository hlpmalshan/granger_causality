"""Exact 38T data/model lineage and nine binary stationary-reference imports."""
import copy
import json
from pathlib import Path
import numpy as np
from src.stats.topo39_support import unit,file_hash,atomic_json,atomic_csv
from src.utils.topo39_environment import configure,TROOT,SROOT
from src.stats.bas38_checkpoints import evidence,FIELDS
from src.ssm.hybrid_gp_refit import array_hash
from src.ssm.trfb38_basis import gaussian_basis,trf_features
from src.ssm.plik38_likelihood import features,B
from src.ssm.geom38_map import Layout,valid
from src.ssm.prof38_model import likelihood
configure()

REFERENCES=[('H0','REF_HIGH_a0000','HIGH',0.,-50517.73380967856),
    ('H025','BRANCH_HIGH_a0250','HIGH',.25,-50516.761240216445),
    ('H1','REF_HIGH_a1000','HIGH',1.,-50517.48916437453),
    ('L0','BRANCH_LOW_a0000','LOW',0.,-50526.375011578224),
    ('L025','BRANCH_LOW_a0250','LOW',.25,-50525.95734227973),
    ('L05','BRANCH_LOW_a0500','LOW',.5,-50525.656935671126),
    ('L075','BRANCH_LOW_a0750','LOW',.75,-50525.42228343748),
    ('L1','BRANCH_LOW_a1000','LOW',1.,-50525.22458923305),
    ('D1','DIRECT_S0_a1000','DIRECT',1.,-50528.01544934775)]


class ReferenceFailure(ValueError):category='REFERENCE_CHECKPOINT_VALIDATION_FAILURE'
class ModelMismatch(ValueError):category='MODEL_CONFIGURATION_MISMATCH'


def model_identity(bundle,initial,parent_cfg):
    for source in ('src/ssm/trfb38_basis.py','src/ssm/plik38_likelihood.py','src/ssm/restart38_drive.py','src/ssm/align38_model.py','src/ssm/prof38_model.py'):
        if file_hash(source)!=parent_cfg['implementation_hashes'][source]:raise ModelMismatch('Frozen 38T model source changed: '+source)
    data=bundle['data']
    if data['A'].shape!=(5,20,20) or data['y'].shape!=(1000,40) or data['B'].shape!=(21,20,1) or data['Theta_true'].shape!=(20,1,4):
        raise ModelMismatch('Frozen data/model dimensions differ')
    # 38T reconstructs the exact historical basis; it did not save a separate basis array.
    # Its frozen source hash plus 38B's original numerical hash identify the same values.
    basis=gaussian_basis();historical=json.loads(Path('results/experiment_38b_trf_b/basis_config.json').read_text())
    if basis.shape!=(21,4) or array_hash(basis)!=historical['basis_SHA256']:raise ModelMismatch('Historical TRF basis values differ')
    phi=features(data)
    observed=trf_features(np.vstack((data['input_prehistory'],data['u'])),basis)[-1000:]
    if array_hash(phi)!=array_hash(observed):raise ModelMismatch('TRF ordering/prehistory mismatch')
    record=dict(dataset_arrays={k:array_hash(v) for k,v in data.items() if isinstance(v,np.ndarray)},
        anchor_arrays={k:array_hash(v) for k,v in bundle['anchor'].items()},C_SHA256=array_hash(data['C']),R_SHA256=array_hash(data['R']),
        basis_SHA256=array_hash(basis),input_features_SHA256=array_hash(phi),initial_hashes={k:array_hash(v) for k,v in initial.items()},
        basis_normalization=historical['normalization'],lag_convention='0..20 inclusive; observed 20-sample input prehistory',
        input_feature_order='input-major then basis',reference='Frozen 38T source and exact dataset; 38B original basis value hash',
        M_x=20,M_y=40,T=1000,p=5,q=20,number_of_TRF_basis_functions=4)
    return record,basis,phi


def import_states(root,cfg,digest):
    root=Path(root);manifest=root/'historical_state_manifest.json'
    if manifest.exists():
        saved=json.loads(manifest.read_text())
        if saved['configuration_digest']!=digest:raise ReferenceFailure('Reference configuration changed')
        for key in ['DATA','FIXED_INITIAL','MODEL_IDENTITY']+['REF_'+r[0] for r in REFERENCES]:
            if unit(root,digest,key) is None:raise ReferenceFailure('Missing imported binary '+key)
        for row in saved['source_files']:
            if file_hash(row['path'])!=row['SHA256']:raise ReferenceFailure('Historical reference changed')
        return
    parent=json.loads((TROOT/'experiment_config.json').read_text());bundle=unit(TROOT,cfg['T_digest'],'DATA')
    initial=unit(TROOT,cfg['T_digest'],'FIXED_INITIAL');identity,basis,phi=model_identity(bundle,initial,parent)
    unit(root,digest,'DATA',lambda:copy.deepcopy(bundle));unit(root,digest,'FIXED_INITIAL',lambda:copy.deepcopy(initial))
    unit(root,digest,'MODEL_IDENTITY',lambda:dict(record=identity,basis=basis,input_features=phi))
    copied,_,_=model_identity(unit(root,digest,'DATA'),unit(root,digest,'FIXED_INITIAL'),parent)
    if copied!=identity:raise ModelMismatch('Copied data/initial state changed')
    atomic_json(identity,root/'model_compatibility.json')
    paths=[TROOT/'experiment_config.json',TROOT/'artifacts/DATA.pkl',TROOT/'artifacts/FIXED_INITIAL.pkl',Path('results/experiment_38b_trf_b/basis_config.json')]
    rows=[];data,anchor=bundle['data'],bundle['anchor']
    try:
        for label,key,branch,alpha,expected in REFERENCES:
            source=unit(TROOT,cfg['T_digest'],key);state=source['state'];param=copy.deepcopy(source['param'])
            if not source['summary']['stationary'] or source['summary']['alpha']!=alpha:raise ReferenceFailure('Reference is not stationary at expected alpha')
            values=evidence(state);np.testing.assert_array_equal(Layout(param,15,0).pack(param),state.x)
            path=(SROOT/'checkpoints/alpha1_stationary.npz') if label=='H1' else TROOT/'checkpoints'/branch.lower()/f"alpha_{alpha:.2f}.npz".replace('.','p',1)
            metadata=json.loads(path.with_suffix('.sha256.json').read_text())
            expected_digest=cfg['S_digest'] if label=='H1' else cfg['T_digest']
            if metadata['SHA256']!=file_hash(path) or metadata['configuration_digest']!=expected_digest or metadata['verification_sweeps']!=5:
                raise ReferenceFailure('Stationary NPZ provenance mismatch: '+label)
            with np.load(path,allow_pickle=False) as export:
                if float(export['alpha'])!=alpha or str(export['initial_state_reference'])!='REF_IND' or str(export['likelihood_jitter'])!='NO_JITTER':raise ReferenceFailure('Reference objective/alpha mismatch')
                if str(export['configuration_digest'])!=expected_digest:raise ReferenceFailure('NPZ digest mismatch')
                if export['verification_columns'].tolist()!=list(FIELDS):raise ReferenceFailure('Verification columns differ')
                for k in param:np.testing.assert_array_equal(param[k],export[k])
                np.testing.assert_array_equal(export['B'],B(param));np.testing.assert_array_equal(export['verification_values'],values)
                for k in initial:np.testing.assert_array_equal(initial[k],export['initial_'+k])
                saved_ll=float(export['aligned_loglik'])
            fixed=anchor['A'][:,15,0]+alpha*(data['A'][:,15,0]-anchor['A'][:,15,0]);okay,checks=valid(param,Layout(param,15,0),fixed)
            ll=likelihood(data,param,initial)
            if not okay or not np.isfinite(ll) or max(abs(ll-saved_ll),abs(ll-expected),abs(ll-state.ll))>=1e-8:raise ReferenceFailure('Reference replay failed: '+label)
            catalog_branch={'HIGH':'IMPORTED_HIGH','LOW':'LOW_38T','DIRECT':'DIRECT_IMPORTED'}[branch]
            item=dict(kind='REFERENCE',branch=catalog_branch,phase='REFERENCE',alpha=alpha,reference_id=label)
            row=dict(reference=label,branch=catalog_branch,alpha=alpha,stationary=True,verification_streak=5,observed_loglik=ll,
                expected_loglik=expected,replay_error=abs(ll-saved_ll),charged_evaluations=0,**checks)
            value=dict(item=item,state=state,param=param,summary=row,provenance=dict(source_key=key,source_digest=cfg['T_digest']))
            unit(root,digest,'REF_'+label,lambda:value);rows.append(row)
            paths.extend([path,path.with_suffix('.sha256.json'),TROOT/'artifacts'/(key+'.pkl')])
        atomic_csv(rows,root/'reference_checkpoint_validation.csv')
        atomic_json(dict(configuration_digest=digest,all_passed=True,source_files=[dict(path=str(p),SHA256=file_hash(p)) for p in paths]),manifest)
    except (ValueError,KeyError,AssertionError,OSError,TypeError) as error:
        raise ReferenceFailure(str(error)) from error
