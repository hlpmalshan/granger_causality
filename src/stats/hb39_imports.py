"""Exact high-basin binary checkpoint validation and read-only import."""
import copy
import json
from pathlib import Path
import numpy as np
from src.stats.hb39_support import unit,atomic_csv,atomic_json,file_hash,GRID,name
from src.stats.topo39_support import point_key
from src.stats.topo39_imports import model_identity,ReferenceFailure,ModelMismatch
from src.stats.bas38_checkpoints import evidence,FIELDS
from src.ssm.geom38_map import Layout,valid
from src.ssm.plik38_likelihood import B
from src.ssm.prof38_model import likelihood
from src.utils.hb39_environment import AROOT,TROOT,SROOT,configure
configure()


def source_key(alpha):
    if alpha==1.:return 'REF_H1'
    return point_key('LOCAL_TRUTH_LOWER' if alpha<1 else 'LOCAL_TRUTH_UPPER','OUT',alpha)


def import_states(root,cfg,digest):
    root=Path(root);manifest=root/'historical_state_manifest.json'
    if manifest.exists():
        saved=json.loads(manifest.read_text())
        if saved['configuration_digest']!=digest:raise ReferenceFailure('Imported state digest changed')
        for key in ['DATA','FIXED_INITIAL','MODEL_IDENTITY','H1']+[name(3,a) for a in GRID]:
            if unit(root,digest,key) is None:raise ReferenceFailure('Missing imported binary '+key)
        for row in saved['source_files']:
            if file_hash(row['path'])!=row['SHA256']:raise ReferenceFailure('Historical checkpoint changed')
        return
    decision=json.loads((AROOT/'decision_details.json').read_text())
    if not decision.get('complete') or not decision.get('SAFE_FOR_HIGH_BASIN_PROFILE'):raise ReferenceFailure('39A local high basin was not validated')
    bundle=unit(AROOT,cfg['A_digest'],'DATA');initial=unit(AROOT,cfg['A_digest'],'FIXED_INITIAL')
    model=unit(AROOT,cfg['A_digest'],'MODEL_IDENTITY')
    parent=json.loads((TROOT/'experiment_config.json').read_text())
    identity,basis,phi=model_identity(bundle,initial,parent)
    if identity!=model['record']:raise ModelMismatch('39A dataset/model hashes differ')
    np.testing.assert_array_equal(basis,model['basis']);np.testing.assert_array_equal(phi,model['input_features'])
    for key,value in [('DATA',bundle),('FIXED_INITIAL',initial),('MODEL_IDENTITY',model)]:unit(root,digest,key,lambda value=value:copy.deepcopy(value))
    rows=[];paths=[AROOT/'experiment_config.json',AROOT/'decision_details.json',AROOT/'artifacts/DATA.pkl',AROOT/'artifacts/FIXED_INITIAL.pkl']
    for alpha in GRID:
        key=source_key(alpha);value=unit(AROOT,cfg['A_digest'],key)
        if value is None or not value['summary']['stationary'] or value['summary']['alpha']!=alpha:raise ReferenceFailure('Missing stationary N3 '+key)
        state=value['state'];param=value['param'];values=evidence(state)
        np.testing.assert_array_equal(Layout(param,15,0).pack(param),state.x)
        path=SROOT/'checkpoints/alpha1_stationary.npz' if alpha==1 else Path(value['stationary_checkpoint'])
        meta=json.loads(path.with_suffix('.sha256.json').read_text())
        expected_digest=json.loads((AROOT/'experiment_config.json').read_text())['S_digest'] if alpha==1 else cfg['A_digest']
        if meta['SHA256']!=file_hash(path) or meta['configuration_digest']!=expected_digest or meta['verification_sweeps']!=5:raise ReferenceFailure('N3 NPZ provenance mismatch')
        with np.load(path,allow_pickle=False) as exported:
            if float(exported['alpha'])!=alpha or str(exported['configuration_digest'])!=expected_digest:raise ReferenceFailure('N3 identity mismatch')
            if str(exported['initial_state_reference'])!='REF_IND' or str(exported['likelihood_jitter'])!='NO_JITTER':raise ReferenceFailure('N3 objective mismatch')
            if exported['verification_columns'].tolist()!=list(FIELDS):raise ReferenceFailure('Verification columns mismatch')
            np.testing.assert_array_equal(exported['verification_values'],values)
            for k in param:np.testing.assert_array_equal(param[k],exported[k])
            for k in initial:np.testing.assert_array_equal(initial[k],exported['initial_'+k])
            np.testing.assert_array_equal(B(param),exported['B']);saved_ll=float(exported['aligned_loglik'])
        fixed=bundle['anchor']['A'][:,15,0]+alpha*(bundle['data']['A'][:,15,0]-bundle['anchor']['A'][:,15,0])
        okay,checks=valid(param,Layout(param,15,0),fixed);ll=likelihood(bundle['data'],param,initial)
        error=max(abs(ll-saved_ll),abs(ll-state.ll),abs(ll-value['summary']['observed_loglik']))
        if not okay or not np.isfinite(ll) or error>=1e-8:raise ReferenceFailure('N3 likelihood replay failed at '+str(alpha))
        row=dict(level=3,alpha=alpha,source_key=key,status='IMPORTED_39A_STATIONARY',stationary=True,valid=True,
            observed_loglik=ll,replay_error=error,verification_streak=5,charged_evaluations=0,**checks)
        imported=dict(completed=True,param=copy.deepcopy(param),state=state,summary=row,provenance=dict(source_key=key,source_digest=cfg['A_digest']))
        unit(root,digest,name(3,alpha),lambda:imported)
        if alpha==1.:unit(root,digest,'H1',lambda:imported)
        rows.append(row);paths.extend([path,path.with_suffix('.sha256.json'),AROOT/'artifacts'/(key+'.pkl'),AROOT/'artifacts'/(key+'.sha256.json')])
    atomic_csv(rows,root/'checkpoint_validation.csv')
    atomic_json(dict(configuration_digest=digest,all_passed=True,source_files=[dict(path=str(p),SHA256=file_hash(p)) for p in paths]),manifest)
