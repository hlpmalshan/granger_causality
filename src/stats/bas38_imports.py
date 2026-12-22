"""Read-only binary imports of the three stationary references and direct seed."""
import copy
import json
from pathlib import Path
import numpy as np
from src.utils.bas38_environment import configure,RROOT,SROOT,PROOT
from src.stats.bas38_support import unit,atomic_json,atomic_csv,file_hash,reference_key,point_key
from src.stats.bas38_checkpoints import evidence,FIELDS,export_stationary
from src.ssm.prof38_model import likelihood
from src.ssm.geom38_map import Layout,valid
from src.ssm.plik38_likelihood import B,features
from src.ssm.align38_model import initial_distribution
from src.utils.gp_nonvar_model_checkpoint import load_model
configure()

EXPECTED={('HIGH',0.):-50517.73380967856,('HIGH',1.):-50517.48916437453,('LOW',0.):-50526.375011578224}
EXPECTED_GAP=8.641201899663429


class ReferenceFailure(ValueError):
    category='REFERENCE_CHECKPOINT_VALIDATION_FAILURE'


def import_states(root,cfg,digest):
    root=Path(root);manifest=root/'historical_state_manifest.json'
    keys=['DATA','FIXED_INITIAL','SEED_DIRECT_A1']+[reference_key(b,a) for b,a in EXPECTED]+[point_key(b,0.) for b in ('HIGH','LOW')]
    if manifest.exists():
        saved=json.loads(manifest.read_text())
        if saved['configuration_digest']!=digest:raise ReferenceFailure('Imported-state configuration changed')
        if any(unit(root,digest,key) is None for key in keys):raise ReferenceFailure('Required imported binary state missing')
        for source in saved['source_files']:
            if file_hash(source['path'])!=source['SHA256']:raise ReferenceFailure('Imported source changed')
        return
    try:
        bundle=unit(RROOT,cfg['R_digest'],'DATA');data,anchor=bundle['data'],bundle['anchor']
        initial=unit(RROOT,cfg['R_digest'],'FIXED_INITIAL')
        if data['A'].shape!=(5,20,20) or data['y'].shape!=(1000,40):raise ReferenceFailure('Frozen data dimensions changed')
        expected_initial=initial_distribution(anchor,features(data))
        for k in initial:np.testing.assert_array_equal(initial[k],expected_initial[k])
        unit(root,digest,'DATA',lambda:bundle);unit(root,digest,'FIXED_INITIAL',lambda:initial)
        paths=[RROOT/'experiment_config.json',SROOT/'experiment_config.json',PROOT/'experiment_config.json',
               RROOT/'artifacts/DATA.pkl',RROOT/'artifacts/FIXED_INITIAL.pkl']
        rows=[]
        for (branch,alpha),expected in EXPECTED.items():
            if branch=='HIGH':
                path=SROOT/'checkpoints'/f'alpha{int(alpha)}_stationary.npz'
                meta=json.loads(path.with_suffix('.sha256.json').read_text())
                if meta['SHA256']!=file_hash(path) or meta['configuration_digest']!=cfg['S_digest'] or not meta['stationary'] or meta['verification_sweeps']!=5:
                    raise ReferenceFailure('38S stationary export hash/configuration mismatch')
                source=unit(SROOT,cfg['S_digest'],f'ALPHA{int(alpha)}')
                values=evidence(source['state'])
                with np.load(path,allow_pickle=False) as saved:
                    param={k:saved[k].copy() for k in ('A','Theta','Q')}
                    if str(saved['configuration_digest'])!=cfg['S_digest'] or float(saved['alpha'])!=alpha:
                        raise ReferenceFailure('38S export identity mismatch')
                    if str(saved['initial_state_reference'])!='REF_IND' or str(saved['likelihood_jitter'])!='NO_JITTER':
                        raise ReferenceFailure('38S export objective mismatch')
                    if saved['verification_columns'].tolist()!=list(FIELDS):raise ReferenceFailure('Verification column mismatch')
                    np.testing.assert_array_equal(saved['verification_values'],values)
                    np.testing.assert_array_equal(saved['B'],B(param))
                    for k in initial:np.testing.assert_array_equal(saved['initial_'+k],initial[k])
                    for k in param:np.testing.assert_array_equal(param[k],source['param'][k])
                    saved_ll=float(saved['aligned_loglik'])
                paths.extend([path,path.with_suffix('.sha256.json'),SROOT/'artifacts'/f'ALPHA{int(alpha)}.pkl'])
            else:
                key='ENDPOINT_S0_IND_a00000_N3';source=unit(RROOT,cfg['R_digest'],key)
                param=copy.deepcopy(source['param']);saved_ll=source['summary']['observed_loglik']
                if source['item']['alpha']!=0 or source['item']['start_label']!='S0_IND':raise ReferenceFailure('38R low reference identity mismatch')
                binary=RROOT/'checkpoints'/key/'state.pkl'
                checkpoint=load_model(binary,cfg['R_digest'])
                np.testing.assert_array_equal(checkpoint.x,source['state'].x)
                if checkpoint.history_!=source['state'].history_:raise ReferenceFailure('38R final checkpoint and artifact differ')
                evidence(checkpoint);paths.extend([RROOT/'artifacts'/(key+'.pkl'),binary.with_suffix('.pkl.model.json')])
                pointer=json.loads(binary.with_suffix('.pkl.model.json').read_text());paths.append(binary.parent/pointer['state_file'])
            state=source['state'];evidence(state)
            np.testing.assert_array_equal(Layout(param,15,0).pack(param),state.x)
            fixed=anchor['A'][:,15,0]+alpha*(data['A'][:,15,0]-anchor['A'][:,15,0])
            okay,checks=valid(param,Layout(param,15,0),fixed)
            ll=likelihood(data,param,initial)
            if not okay or not np.isfinite(ll) or max(abs(ll-saved_ll),abs(ll-expected),abs(ll-state.ll))>=1e-8:
                raise ReferenceFailure('Stationary reference replay failed: '+branch+str(alpha))
            row=dict(branch=branch,alpha=alpha,stationary=True,status='IMPORTED_STATIONARY',observed_loglik=ll,
                expected_loglik=expected,replay_error=abs(ll-saved_ll),verification_streak=5,charged_evaluations=0,source_charged_evaluations=state.used,**checks)
            item=dict(kind='REFERENCE',branch=branch,start_label=branch,alpha=alpha,level=3,target=15,source=0)
            value=dict(completed=True,item=item,param=param,state=state,summary=row,
                provenance=dict(source='38S_RERUN' if branch=='HIGH' else '38R_RERUN',source_digest=cfg['S_digest'] if branch=='HIGH' else cfg['R_digest']))
            unit(root,digest,reference_key(branch,alpha),lambda:value)
            if alpha==0:
                unit(root,digest,point_key(branch,alpha),lambda:value)
                export_stationary(root,digest,branch,alpha,value,initial)
            rows.append(row)
        gap=rows[0]['observed_loglik']-rows[2]['observed_loglik']
        if abs(gap-EXPECTED_GAP)>=1e-8:raise ReferenceFailure('Alpha0 basin gap reproduction failed')
        source=unit(PROOT,cfg['P_digest'],'ACC_MISSED_a1000_S0_IND')
        planned=unit(RROOT,cfg['R_digest'],'SEED_S0_a1');param=copy.deepcopy(source['param'])
        for k in param:np.testing.assert_array_equal(param[k],planned['param'][k])
        for k,v in dict(network_seed=370102,replicate=1,rho_u=0.,target=15,source=0,T=1000,alpha=1.,start_label='S0_IND').items():
            if source['item'][k]!=v:raise ReferenceFailure('Exact final 38P S0 seed identity mismatch')
        np.testing.assert_array_equal(Layout(param,15,0).pack(param),source['state'].x)
        if not source['state'].finished:raise ReferenceFailure('38P S0 source is not final')
        ll=likelihood(data,param,initial)
        if not np.isfinite(ll) or abs(ll-planned['observed_loglik'])>=1e-8:raise ReferenceFailure('Exact S0 seed aligned replay failed')
        unit(root,digest,'SEED_DIRECT_A1',lambda:dict(param=param,observed_loglik=ll,provenance='EXACT_FINAL_38P_ALPHA1_S0'))
        paths.extend([PROOT/'artifacts/ACC_MISSED_a1000_S0_IND.pkl',RROOT/'artifacts/SEED_S0_a1.pkl'])
        atomic_csv(rows,root/'reference_checkpoint_validation.csv')
        atomic_json(dict(configuration_digest=digest,all_passed=True,alpha0_basin_gap=gap,expected_gap=EXPECTED_GAP,
            direct_seed_replay_error=abs(ll-planned['observed_loglik']),source_files=[dict(path=str(p),SHA256=file_hash(p)) for p in paths]),manifest)
    except (ValueError,KeyError,AssertionError,OSError,TypeError) as error:
        raise ReferenceFailure(str(error)) from error
