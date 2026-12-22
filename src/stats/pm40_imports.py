"""Import exact data; separate estimator inputs from oracle evaluation data."""
import json
from pathlib import Path
import numpy as np
from src.stats.pm40_support import unit,atomic_json,atomic_csv,BROOT,TROOT,file_hash
from src.stats.topo39_imports import model_identity,ModelMismatch
from src.ssm.pm40_initialization import initializations
from src.ssm.pm40_moments import observed_inputs
from src.stats.pm40_metrics import reference
from src.ssm.trfb38_basis import reconstruct_B,gaussian_basis
from src.utils.pm40_environment import configure
configure()


def import_states(root,cfg,digest):
    root=Path(root);manifest=root/'historical_state_manifest.json'
    keys=('DATA','OBSERVED','MODEL_IDENTITY','STARTS','ORACLE_NUISANCE','EVALUATION_REFERENCE')
    if manifest.exists():
        prior=json.loads(manifest.read_text())
        if prior['configuration_digest']!=digest:raise ModelMismatch('Imported data digest changed')
        for key in keys:
            if unit(root,digest,key) is None:raise ModelMismatch('Missing imported '+key)
        return
    bundle=unit(BROOT,cfg['B_digest'],'DATA');initial=unit(BROOT,cfg['B_digest'],'FIXED_INITIAL')
    model=unit(BROOT,cfg['B_digest'],'MODEL_IDENTITY');parent=json.loads((TROOT/'experiment_config.json').read_text())
    record,basis,phi=model_identity(bundle,initial,parent)
    if record!=model['record']:raise ModelMismatch('Dataset C/R/TRF differs from 39B')
    np.testing.assert_array_equal(basis,model['basis']);np.testing.assert_array_equal(phi,model['input_features'])
    data=bundle['data'];starts,records=initializations(len(data['A']),len(data['Q']),data['u'].shape[1])
    np.testing.assert_allclose(reconstruct_B(data['Theta_true'],gaussian_basis()),data['B'],rtol=0,atol=1e-14)
    values=dict(DATA=bundle,OBSERVED=observed_inputs(data),MODEL_IDENTITY=model,STARTS=dict(starts=starts,records=records),
        ORACLE_NUISANCE=dict(Theta=data['Theta_true'].copy(),Q=data['Q'].copy()),EVALUATION_REFERENCE=reference(data,bundle['anchor'],cfg))
    for key in keys:unit(root,digest,key,lambda key=key:values[key])
    atomic_csv(records,root/'initialization_manifest.csv');atomic_json(record,root/'data_model_identity.json')
    atomic_json(dict(configuration_digest=digest,source_digest=cfg['B_digest'],same_dataset_C_R_TRF=True,
        estimator_keys=list(values['OBSERVED']),truth_A_excluded=True,source_files=[dict(path=str(BROOT/'artifacts/DATA.pkl'),SHA256=file_hash(BROOT/'artifacts/DATA.pkl'))]),manifest)
