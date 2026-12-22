"""Import immutable stationary 38S exports and exact final 38P S0 states."""
import copy
import json
from pathlib import Path
import numpy as np
from src.stats.prof38_support import unit,endpoint,name,atomic_csv,atomic_json,file_hash
from src.utils.prof38_environment import QROOT,PROOT,SROOT
from src.ssm.prof38_model import likelihood
from src.ssm.geom38_map import Layout,valid
from src.ssm.plik38_likelihood import B

EXPECTED=(-50517.73380967856,-50517.48916437453)
EXPECTED_DELTA=.24464530403201934


class StationaryCheckpointFailure(ValueError):
    category='STATIONARY_CHECKPOINT_VALIDATION_FAILURE'


def verification_evidence(state,columns,values):
    tail=state.history_[-5:]
    if not state.stationary or state.verification_streak!=5 or len(tail)!=5:
        raise StationaryCheckpointFailure('Stationary checkpoint lacks five-sweep evidence')
    if not all(r.get('is_verification_sweep') and r.get('passed') and r.get('undamped_ordinary')
               and not r.get('accelerated_proposal') for r in tail):
        raise StationaryCheckpointFailure('Verification contains accelerated or failed sweeps')
    expected=np.array([[r[k] for k in columns] for r in tail])
    if values.shape!=(5,8) or not np.array_equal(expected,values) or not np.isfinite(values).all():
        raise StationaryCheckpointFailure('Stationary export evidence differs from saved trajectory')
    evidence=dict(zip(columns,values.T))
    for key in ('fixed_point_residual','A_change','B_change','Q_change'):
        if np.any(evidence[key]>=1e-5):raise StationaryCheckpointFailure('Verification threshold failed: '+key)
    for key,limit in [('relative_loglik_change',1e-8),('tested_edge_constraint_error',1e-12),('spectral_radius',.995)]:
        if np.any(evidence[key]>=limit):raise StationaryCheckpointFailure('Verification threshold failed: '+key)
    if np.any(evidence['Q_min']<=0):raise StationaryCheckpointFailure('Nonpositive process variance')


def import_states(root,cfg,digest):
    root=Path(root);manifest=root/'historical_state_manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text())['configuration_digest']!=digest:
            raise StationaryCheckpointFailure('Imported-state digest changed')
        for key in ('DATA','FIXED_INITIAL','SEED_S0_a0','SEED_S0_a1','COMPLETE_REFERENCE',name(endpoint(0.)),name(endpoint(1.))):
            if unit(root,digest,key) is None:raise StationaryCheckpointFailure('Missing imported input '+key)
        return
    bundle=unit(QROOT,cfg['parent_digest'],'DATA');data,anchor=bundle['data'],bundle['anchor']
    initial=unit(QROOT,cfg['parent_digest'],'FIXED_REFERENCES')['REF_IND']
    if data['A'].shape!=(5,20,20) or data['y'].shape!=(1000,40):raise StationaryCheckpointFailure('Frozen case dimensions changed')
    unit(root,digest,'DATA',lambda:bundle);unit(root,digest,'FIXED_INITIAL',lambda:initial)
    paths=[QROOT/'experiment_config.json',QROOT/'artifacts/DATA.pkl',QROOT/'artifacts/FIXED_REFERENCES.pkl',
           SROOT/'experiment_config.json',PROOT/'experiment_config.json']
    rows=[]
    try:
        for alpha in (0,1):
            path=SROOT/'checkpoints'/f'alpha{alpha}_stationary.npz'
            metadata=path.with_suffix('.sha256.json');meta=json.loads(metadata.read_text())
            if meta['SHA256']!=file_hash(path) or meta['configuration_digest']!=cfg['S_digest'] or not meta['stationary'] or meta['verification_sweeps']!=5:
                raise StationaryCheckpointFailure('Stationary export hash/configuration/evidence mismatch')
            saved=unit(SROOT,cfg['S_digest'],f'ALPHA{alpha}');state=saved['state']
            with np.load(path,allow_pickle=False) as export:
                param={k:export[k].copy() for k in ('A','Theta','Q')}
                if str(export['configuration_digest'])!=cfg['S_digest'] or float(export['alpha'])!=alpha:
                    raise StationaryCheckpointFailure('Stationary export identity mismatch')
                if str(export['initial_state_reference'])!='REF_IND' or str(export['likelihood_jitter'])!='NO_JITTER':
                    raise StationaryCheckpointFailure('Stationary export objective mismatch')
                for k in ('mean','covariance'):np.testing.assert_array_equal(export['initial_'+k],initial[k])
                for k in param:np.testing.assert_array_equal(param[k],saved['param'][k])
                np.testing.assert_array_equal(export['B'],B(param))
                verification_evidence(state,export['verification_columns'].tolist(),export['verification_values'])
                exported_ll=float(export['aligned_loglik'])
            fixed=anchor['A'][:,15,0]+alpha*(data['A'][:,15,0]-anchor['A'][:,15,0])
            okay,check=valid(param,Layout(param,15,0),fixed);ll=likelihood(data,param,initial)
            if not okay or max(abs(ll-exported_ll),abs(ll-state.ll),abs(ll-EXPECTED[alpha]))>=1e-8:
                raise StationaryCheckpointFailure('Stationary checkpoint likelihood replay failed')
            item=endpoint(alpha)
            row=dict(item,profile_name='N3_FULL_MODEL',stationary=True,status='IMPORTED_38S_STATIONARY',
                     observed_loglik=ll,expected_loglik=EXPECTED[alpha],replay_error=abs(ll-exported_ll),
                     verification_streak=5,charged_evaluations=0,source_charged_evaluations=state.used,**check)
            rows.append(row)
            # Imported primary states never enter a fit job. Historical sweeps are evidence, not rerun work.
            unit(root,digest,name(item),lambda:dict(completed=True,item=item,param=param,state=None,summary=row))
            unit(root,digest,'SEED_S2_a'+str(alpha),lambda:dict(param=param,observed_loglik=ll,item=item))
            paths.extend([path,metadata,SROOT/'artifacts'/f'ALPHA{alpha}.pkl',SROOT/'artifacts'/f'ALPHA{alpha}.sha256.json'])
            key=f'ACC_MISSED_a{alpha*1000:04d}_S0_IND';prior=unit(PROOT,cfg['P_digest'],key)
            wanted=endpoint(alpha,'S0_IND')
            for k in ('alpha','start_label','target','source','network_seed','replicate','rho_u','T'):
                if prior['item'][k]!=wanted[k]:raise StationaryCheckpointFailure('38P S0 case mismatch')
            p=copy.deepcopy(prior['param']);np.testing.assert_array_equal(Layout(p,15,0).pack(p),prior['state'].x)
            okay,check=valid(p,Layout(p,15,0),fixed)
            if not okay or not prior['state'].finished:raise StationaryCheckpointFailure('38P S0 final state invalid')
            s0ll=likelihood(data,p,initial)
            unit(root,digest,'SEED_S0_a'+str(alpha),lambda:dict(param=p,observed_loglik=s0ll,item=wanted,
                source='EXACT_FINAL_38P_S0',source_charged_evaluations=prior['state'].used,source_path=str(PROOT/'artifacts'/(key+'.pkl'))))
            paths.extend([PROOT/'artifacts'/(key+'.pkl'),PROOT/'artifacts'/(key+'.sha256.json')])
        delta=rows[1]['observed_loglik']-rows[0]['observed_loglik']
        if abs(delta-EXPECTED_DELTA)>=1e-8 or abs(delta)>2:raise StationaryCheckpointFailure('Frozen endpoint comparison mismatch')
        historical=unit(PROOT,cfg['P_digest'],'COMPLETE_LOCAL')
        unit(root,digest,'COMPLETE_REFERENCE',lambda:next(r for r in historical if r['alpha']==1.))
        from src.stats.prof38_complete import calculate
        unit(root,digest,'COMPLETE_GRID',lambda:calculate(data,anchor,cfg,unit(root,digest,'COMPLETE_REFERENCE')))
        paths.append(PROOT/'artifacts/COMPLETE_LOCAL.pkl')
        atomic_csv(rows,root/'stationary_checkpoint_validation.csv')
        atomic_csv([dict(alpha0_loglik=rows[0]['observed_loglik'],alpha1_loglik=rows[1]['observed_loglik'],Delta_loglik=delta,
            expected_delta=EXPECTED_DELTA,delta_error=abs(delta-EXPECTED_DELTA),ENDPOINTS_EQUIVALENT=True,frozen=True)],root/'endpoint_confirmation.csv')
        atomic_json(dict(open=True,Delta_loglik=delta,start='EXACT_FINAL_38P_S0',primary='IMPORTED_38S_S2'),root/'basin_gate.json')
        atomic_json(dict(configuration_digest=digest,all_passed=True,source_files=[dict(path=str(p),SHA256=file_hash(p)) for p in paths]),manifest)
    except (ValueError,KeyError,AssertionError,OSError) as error:
        raise StationaryCheckpointFailure(str(error)) from error
