"""Frozen, atomic, sequential development/confirmation study for 36EC-D."""
import copy
from importlib.metadata import version
import json
import os
from pathlib import Path
import signal
import sys
import time
import numpy as np
from src.ssm import vb_fixed_point_tangent as fp
from src.ssm.meg_leadfield_assets import file_hash
from src.ssm.vb_ard_bq_continuation import continue_vb_ard_bq_fit
from src.ssm.vb_fixed_point_data_tangent import DataLinearization
from src.stats.fixed_point_jvp_workflow import model_vector
from src.stats import reduced_estimator_uq as numerical
from src.utils.edge_uq_experiment_support import (atomic_json,atomic_csv,checkpoint_load,
    checkpoint_save,initialize_directory,configuration_digest,peak_ram_bytes)
from src.utils.experiment_live_progress import Progress
from src.utils.reduced_estimator_uq_guard import reduced_guard

OUTPUT=Path('results/experiment_36ec_d_reduced_estimator_aligned_uq')
MODULE='experiments.experiment_36ec_d_reduced_estimator_aligned_uq'
STOP_REQUESTED=False
ACTIVE_ROOT=None


def configuration():
    parent_path=Path('results/experiment_36ec_a_fixed_point_jvp_validation/experiment_config.json')
    parent=json.loads(parent_path.read_text(encoding='utf8'))
    protected={p:h for p,h in parent['protected_inputs'].items() if Path(p).suffix=='.py'}
    protected.update(parent['implementation_hashes'])
    protected[str(parent_path)]=file_hash(parent_path)
    Cpath=parent['C_path'];protected[Cpath]=file_hash(Cpath)
    for stem in ('experiment_36ec_b_vjp_adjoint_validation','experiment_36ec_c_scalable_adjoint_solver/history_audit_repair',
                 'experiment_36eb_debiasing_operator_geometry'):
        for name in ('experiment_config.json','_COMPLETED.json','decision_summary.csv'):
            path=Path('results')/stem/name
            if path.exists(): protected[str(path)]=file_hash(path)
    own=[Path('src/stats')/f'reduced_estimator_uq{suffix}.py' for suffix in ('','_workflow','_reporting')]
    own += [Path('src/ssm/vb_fixed_point_data_tangent.py'),Path('src/utils/reduced_estimator_uq_guard.py'),
            Path('experiments')/(MODULE.split('.')[-1]+'.py')]
    return dict(experiment='36EC-D',results_directory=str(OUTPUT),execution_stage='production',
        M_x=4,M_y=40,p=5,T=1000,nb=3,n_inputs=1,truth_networks=[365100,365101,365102],
        density=.05,lag_extension='repeat_lag2_range',B_scales=[.45,.25,.15],
        Q_true_scalar=.5,R_true_scalar=.6,burn_in=300,input_AR_coefficient=.95,input_noise_std=1.,
        development_replicates=10,confirmation_replicates=10,VB_MAX_ITER=10000,fit_tolerance=1e-7,
        fit_checkpoint_iterations=25,a0=.001,b0=.001,diagonal_prior_precision=1e-4,posterior_jitter=1e-8,
        minimum_valid_per_network_split=8,bootstrap_refits=300,minimum_valid_bootstrap=270,
        mc_levels=[250,500,1000,2000],mc_relative_change_max=.05,
        data_epsilon_grid=[1e-4,3e-5,1e-5],data_JVP_tolerance=1e-7,dense_tolerance=1e-10,
        perturbation_amplitudes=[.02,.05,.10],implicit_relative_error_max=.05,implicit_numerical_floor=1e-6,
        covariance_match_max=.25,covariance_disagreement_min=.50,
        geometry_rule='one column per observability quartile; minimize max absolute whitened coherence, then condition, then indices',
        geometry_rank_required=4,principal_angle_relative_eigengap_min=.10,
        outer_sampling='fixed input within truth family; independent process and observation innovations; outer burn-in 300',
        fitted_simulation='inherited fixed-observed-u bootstrap; zero companion; no added burn-in; 1e-12 companion shift jitter',
        benchmark_covariance_scope='native and HFD local A rows; B,Q,alpha treated as fixed; cross-row covariance omitted',
        covariance_reference_classifier_scope='median relative Frobenius error across off-diagonal five-lag edge groups',
        MC_eigenvalue_change_definition='median elementwise relative eigenvalue change per edge, then median over development anchor edges',
        HFD_spectral_center='A_VB',bias_correction_scope='per_network',
        otherwise_unclassified_failure='EA_UQ_NOT_MATERIALLY_BETTER_THAN_HFD',inferiority_rule='any_metric',
        descriptive_decision_conventions=dict(
            bias='separate coefficient-wise mean over valid development datasets for each truth network',
            otherwise_unclassified_failure='no demonstrated material gain; report basic validity separately and forbid solver work',
            inferiority_rate_change=.10,inferiority_D2_distance_ratio=1.25,
            conventions_are_implementation_defaults=False,conventions_user_approved=True,promotion_gates_unchanged=True),
        frequencies=128,frequency_band=[0.,float(np.pi)],spectral_gradient_grid=[1e-4,3e-5,1e-5],
        spectral_gradient_stability=1e-5,HFD_epsilons=[3e-4,1e-4,3e-5],HAC_bandwidth=10,
        gates=dict(FPR=[.02,.08],TPR_loss_max=.10,coefficient_coverage=[.90,.98],z_SD=[.8,1.2],
            material_group_coverage_gain=.10,absolute_group_coverage=.85,D2_distance_ratio=.75,
            absolute_mean_D2=[3.5,7.5],material_spectral_coverage_gain=.10,
            spectral_coverage=[.90,.98],covariance_error_ratio=.75),
        seed_base=365200,seed_rule='SeedSequence([base, network, split, replicate, stream, draw]) -> one uint64',
        BLAS_threads=1,backend='CPU float64',workers=1,
        numerical_environment=dict(python=sys.version.split()[0],numpy=np.__version__,
            scipy=version('scipy'),pandas=version('pandas')),
        C_path=Cpath,protected_inputs=protected,implementation_hashes={str(p):file_hash(p) for p in own})


def check_sources(config,root):
    checks={p:Path(p).exists() and file_hash(p)==h for p,h in config['protected_inputs'].items()}
    own={p:Path(p).exists() and file_hash(p)==h for p,h in config['implementation_hashes'].items()}
    result=dict(all_protected_inputs_unchanged=all(checks.values()),implementation_unchanged=all(own.values()),
        historical_files_written=False,files=checks,implementation=own)
    atomic_json(result,root/'noninterference_verification.json')
    if not all(checks.values()) or not all(own.values()):
        raise ValueError('Frozen source hash changed; resume refused')
    return result


def seed(config,network,split,replicate,stream,draw=0):
    split_id={'development':0,'confirmation':1}[split]
    return int(np.random.SeedSequence([config['seed_base'],network,split_id,replicate,stream,draw]).generate_state(1,dtype=np.uint64)[0])


def metadata(row):
    return {k:row[k] for k in ('true_network_id','split','replicate_id','dataset_id')}


def development_bias(development,network_ids,scope):
    """Freeze coefficient bias from development truth without pooling networks."""
    if any(row['split']!='development' for row,result in development):
        raise ValueError('Bias estimation accepts development datasets only')
    valid=[(row,result) for row,result in development if result['valid']]
    if scope not in ('pooled','per_network'):
        raise ValueError('Unknown development bias scope: '+scope)
    groups={'pooled':valid} if scope=='pooled' else {
        str(n):[(row,result) for row,result in valid if row['true_network_id']==n] for n in network_ids}
    bias={}
    for key,part in groups.items():
        if not part:raise ValueError('No valid development datasets for bias group '+key)
        bias[key]=np.mean([result['eta'][:80]-np.hstack(result['truth_A']).ravel()
            for row,result in part],axis=0).tolist()
    return bias


class Study:
    def __init__(self,config):
        self.config=config;self.root,self.digest=initialize_directory(config)
        self.started=time.monotonic();self.previous_seconds=0.;self.guard=None
        self.journal=[]
        if (self.root/'runtime.json').exists():
            previous=json.loads((self.root/'runtime.json').read_text())
            self.previous_seconds=previous.get('elapsed_seconds',0.)

    def stop(self):
        if STOP_REQUESTED or (self.root/'STOP').exists():
            raise InterruptedError('Stopped at a saved work-unit boundary; rerun the same command to resume.')

    def cached(self,path,calculate):
        self.stop();path=self.root/path
        value=checkpoint_load(path,self.digest)
        if value is None:
            start=time.monotonic();value=calculate()
            checkpoint_save(value,path,self.digest)
            self.journal.append(dict(work_unit=str(path.relative_to(self.root)),wall_seconds=time.monotonic()-start))
        return value

    def heartbeat(self,stage,**details):
        elapsed=self.previous_seconds+time.monotonic()-self.started
        atomic_json(dict(stage=stage,elapsed_seconds=elapsed,pid=os.getpid(),**details),self.root/'runtime.json')

    def fit(self,data,key,fit_seed,initial=None):
        try:
            return self._fit(data,key,fit_seed,initial)
        except (np.linalg.LinAlgError,FloatingPointError) as error:
            path=self.root/'checkpoints'/key/'fit.pkl'
            previous=checkpoint_load(path,self.digest)
            failure=dict(model=previous['model'] if previous else None,
                eta=previous['eta'] if previous else np.full(108,np.nan),
                residuals=previous['residuals'] if previous else [],branch='NUMERICAL_FIT_FAILURE',
                valid=False,finished=True,n_iter=previous['n_iter'] if previous else 0,
                wall_seconds=previous['wall_seconds'] if previous else 0.,seed=fit_seed,
                failure_reason=repr(error))
            checkpoint_save(failure,path,self.digest)
            atomic_json({k:failure[k] for k in ('valid','finished','n_iter','wall_seconds','failure_reason')},path.with_suffix('.json'))
            return failure

    def _fit(self,data,key,fit_seed,initial=None):
        cfg=self.config;path=self.root/'checkpoints'/key/'fit.pkl'
        saved=checkpoint_load(path,self.digest)
        if saved is not None and saved['finished']: return saved
        model=saved['model'] if saved is not None else None
        start=time.monotonic();historical=saved.get('wall_seconds',0.) if saved else 0.
        initial_count=model.n_iter_ if model is not None else 0
        pieces=key.split('/');identity=pieces[0].split('_')
        network=identity[0]
        label=f'{network} {identity[1]} {int(identity[2])} fit' if len(identity)==3 else f'{key} fit'
        if len(pieces)>1 and pieces[1].startswith('bootstrap_'):
            label=f"{network} bootstrap {int(pieces[1].split('_')[1])+1}/{cfg['bootstrap_refits']}"
        elif len(pieces)>1 and pieces[1].startswith('implicit_'):
            _,direction,amplitude=pieces[1].split('_')
            label=f'{network} implicit refit {direction}, {amplitude}'
        with Progress(label,cfg['VB_MAX_ITER'],initial=initial_count) as progress:
            while True:
                self.stop()
                if model is None:
                    from experiments.experiment_36a_scalable_edge_uq import fit_model
                    model=fit_model(cfg,data,fit_seed,initial=initial,max_iter=cfg['fit_checkpoint_iterations'])
                else:
                    # A converged canonical step must also pass the next-map block residuals.
                    model.converged_=False
                    continue_vb_ard_bq_fit(model,data['y'],data['u'],
                        min(cfg['VB_MAX_ITER'],model.n_iter_+cfg['fit_checkpoint_iterations']))
                c=numerical.context_from_model(model,data);eta=model_vector(model)
                rows,branch=numerical.residuals(eta,c,cfg['fit_tolerance'])
                valid=bool(model.converged_ and all(r['passed'] for r in rows) and
                    branch!='NONSMOOTH_BRANCH_REQUIRES_REVIEW')
                finished=bool(valid or model.n_iter_>=cfg['VB_MAX_ITER'])
                # Only trajectories are omitted. The continuation recomputes them,
                # while all update histories and posterior parameter moments remain.
                compact=copy.copy(model)
                compact.smooth_result_=None;compact.filtered_state_mean_=None;compact.smoothed_state_mean_=None
                saved=dict(model=compact,eta=eta,residuals=rows,branch=branch,valid=valid,finished=finished,
                    wall_seconds=historical+time.monotonic()-start,n_iter=model.n_iter_,seed=fit_seed)
                checkpoint_save(saved,path,self.digest)
                atomic_json({k:saved[k] for k in ('valid','finished','n_iter','wall_seconds')},path.with_suffix('.json'))
                if finished:
                    progress.label += ' converged' if valid else ' cap reached'
                    progress.total=model.n_iter_
                progress.update(model.n_iter_-progress.done)
                self.heartbeat('fitting',work_unit=key,iteration=model.n_iter_,iteration_cap=cfg['VB_MAX_ITER'])
                if finished:return saved

    def prepare(self):
        cfg=self.config;root=self.root
        check_sources(cfg,root)
        atomic_csv([dict(path=p,sha256=h,role='historical_read_only') for p,h in cfg['protected_inputs'].items()]+
                   [dict(path=p,sha256=h,role='36EC-D_implementation') for p,h in cfg['implementation_hashes'].items()],root/'source_manifest.csv')
        C,geometry,details=numerical.select_geometry(np.load(cfg['C_path']),.6*np.eye(40))
        atomic_csv([geometry],root/'reduced_geometry_summary.csv')
        atomic_csv(details,root/'reduced_geometry_columns.csv')
        white=np.linalg.solve(np.linalg.cholesky(.6*np.eye(40)),C)
        unit=white/np.linalg.norm(white,axis=0)
        atomic_csv([dict(target=i,source=j,whitened_coherence=float(unit[:,i]@unit[:,j]))
            for i in range(4) for j in range(i)],root/'reduced_geometry_coherences.csv')
        np.save(root/'artifacts'/'C_reduced.npy',C)
        (root/'reduced_geometry_selection.md').write_text(
            'The rule is frozen before fits: '+cfg['geometry_rule']+'.\n\n'
            'All 40 sensors and the qualified global scaling are retained. No column is renormalized.\n\n'
            'Selected zero-based original columns: '+geometry['selected_columns']+'.\n',encoding='utf8')
        from experiments.experiment_36a_scalable_edge_uq import generalized_network
        truths={};edges=[];manifest=[]
        for n in cfg['truth_networks']:
            A,mask,diagnostics=generalized_network(4,n,5,'repeat_lag2_range')
            rng=np.random.default_rng(n+19)
            B=np.array([rng.normal(0,s,(4,1)) for s in cfg['B_scales']])
            truths[n]=dict(A=A.tolist(),B=B.tolist(),mask=mask.tolist(),**diagnostics)
            for i in range(4):
                for j in range(4):
                    if i!=j:edges.append(dict(true_network_id=n,target=i,source=j,active=bool(mask[i,j]),
                        **{f'A_lag_{k+1}':float(A[k,i,j]) for k in range(5)}))
            for split in ('development','confirmation'):
                for rep in range(cfg[split+'_replicates']):
                    manifest.append(dict(true_network_id=n,split=split,replicate_id=rep,
                        dataset_id=f'{n}_{split[:3]}_{rep:02}',simulation_seed=seed(cfg,n,split,rep,0),
                        fit_seed=seed(cfg,n,split,rep,1),anchor=bool(split=='development' and rep==0)))
        atomic_json(truths,root/'tiny_truth_networks.json');atomic_csv(edges,root/'tiny_truth_edges.csv')
        atomic_csv(manifest,root/'replicate_manifest.csv')
        return C,truths,manifest,geometry

    def data(self,row,C,truths):
        if row['split']=='confirmation':
            path=self.root/'development_freeze.json'
            if not path.exists() or json.loads(path.read_text())['configuration_digest']!=self.digest:
                raise ValueError('Confirmation observations cannot be loaded before the development freeze')
        def calculate():
            from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data
            from src.varx.varx_generator import generate_colored_input
            n=row['true_network_id'];truth=truths[n];cfg=self.config
            A,B=np.array(truth['A']),np.array(truth['B'])
            u=generate_colored_input(cfg['T']+cfg['burn_in'],.95,1.,random_seed=n+200)
            sim=generate_ssm_varx_p_data(A,B,u,.5*np.eye(4),.6*np.eye(40),C=C,
                burn_in=cfg['burn_in'],random_seed=row['simulation_seed'])
            return dict(A=A,B=B,C=C,Q=.5*np.eye(4),R=.6*np.eye(40),u=sim['u'],y=sim['y'],x=sim['x'],
                mask=np.array(truth['mask']))
        return self.cached(Path('artifacts')/(row['dataset_id']+'_data.pkl'),calculate)

    def primary(self,row,C,truths):
        key=row['dataset_id'];final=Path('artifacts')/(key+'_primary.pkl')
        saved=checkpoint_load(self.root/final,self.digest)
        if saved is not None:return saved
        data=self.data(row,C,truths);fit=self.fit(data,key,row['fit_seed'])
        result=dict(meta=metadata(row),fit={k:v for k,v in fit.items() if k!='model'},valid=False,
            truth_A=data['A'],truth_Q=data['Q'],mask=data['mask'])
        if not fit['valid']:
            result['reason']='fit_or_fixed_point_not_converged'
            checkpoint_save(result,self.root/final,self.digest);return result
        eta=fit['eta'];model=fit['model'];c=numerical.context_from_model(model,data);d=len(eta)
        columns=[]
        with Progress(f'36EC-D {key}: dense G',d) as progress:
            for k in range(d):
                if self.guard is not None and not (self.root/'checkpoints'/key/'G'/f'{k}.pkl').exists():
                    self.guard['dense_columns']+=1
                columns.append(self.cached(Path('checkpoints')/key/'G'/f'{k}.pkl',
                    lambda k=k:fp.jvp_F(eta,np.eye(d)[:,k],c)))
                progress.update()
        G=np.column_stack(columns)
        inverse,checks,spectrum,L=numerical.dense_diagnostics(G,eta,c,row['fit_seed']+1)
        result.update(eta=eta,G=G,inverse=inverse,dense_validation=checks,dense_spectrum=spectrum)
        if not all(r['passed'] for r in checks):
            result['reason']='dense_or_inverse_validation_failed'
            checkpoint_save(result,self.root/final,self.digest);return result
        native=np.zeros((d,d));width=c['m']*c['p']
        for i,V in enumerate(model.A_row_covariances_):native[i*width:(i+1)*width,i*width:(i+1)*width]=V
        fitted=dict(data,A=np.array(model.A_mean_matrices_),B=np.array(model.B_matrices),Q=model.Q)
        def hfd():
            with Progress(f'36EC-D {key}: HFD columns',4*20*3,heartbeat=False) as progress:
                return numerical.hfd_benchmark(fitted,self.root/'checkpoints'/key/'HFD',self.digest,self.root,progress)
        benchmark=self.cached(Path('checkpoints')/key/'hfd.pkl',hfd)
        hfdcov=np.zeros((d,d));hfdcov[:80,:80]=benchmark['A_covariance']
        corrected=eta.copy();corrected[:80]+=benchmark['correction']
        result.update(native=native,hfd_covariance=hfdcov,hfd_center=corrected,hfd_validation=benchmark['validation'],
            valid=bool(benchmark['valid']),reason='ok' if benchmark['valid'] else 'HFD_validation_failed')
        checkpoint_save(result,self.root/final,self.digest)
        self.heartbeat('primary_dataset_complete',dataset_id=key)
        return result

    def derivatives(self,row,primary,C,truths):
        key=row['dataset_id'];cfg=self.config
        data=self.data(row,C,truths);c=numerical.context_from_model(
            checkpoint_load(self.root/'checkpoints'/key/'fit.pkl',self.digest)['model'],data)
        eta=primary['eta'];cache=DataLinearization(eta,c)
        panel=numerical.data_directions(c,seed(cfg,row['true_network_id'],'development',0,2))
        rows=self.cached(Path('checkpoints')/key/'data_validation.pkl',
            lambda:numerical.validate_data_jvp(eta,c,cache,panel,cfg['data_epsilon_grid']))
        implicit=[]
        initial=checkpoint_load(self.root/'checkpoints'/key/'fit.pkl',self.digest)['model']
        for k,dy in enumerate(panel):
            response=primary['inverse']@cache.apply(dy);records=[]
            for amplitude in cfg['perturbation_amplitudes']:
                perturbed=dict(data,y=data['y']+amplitude*dy)
                refit=self.fit(perturbed,f'{key}/implicit_{k}_{amplitude:g}',row['fit_seed'],initial)
                estimate=(refit['eta']-eta)/amplitude
                for name,b in fp.layout(c)['blocks'].items():
                    sl=slice(b['start'],b['stop']);absolute=float(np.linalg.norm(estimate[sl]-response[sl]))
                    rel=absolute/max(float(np.linalg.norm(response[sl])),1e-12)
                    records.append(dict(direction=k,amplitude=amplitude,block=name,relative_error=rel,
                        absolute_error=absolute,refit_valid=refit['valid']))
            for name in fp.layout(c)['blocks']:
                block=sorted([r for r in records if r['block']==name],key=lambda r:r['amplitude'])
                passed,monotone=numerical.implicit_validation_gate(block,cfg['implicit_relative_error_max'],cfg['implicit_numerical_floor'])
                for r in block:r.update(errors_decrease_with_amplitude=monotone,passed=bool(passed))
            implicit.extend(records)
        return rows,implicit

    def forcing(self,row,primary,C,truths,M):
        data=self.data(row,C,truths);key=row['dataset_id']
        model=checkpoint_load(self.root/'checkpoints'/key/'fit.pkl',self.digest)['model']
        c=numerical.context_from_model(model,data);eta=primary['eta'];cache=DataLinearization(eta,c)
        forcing=[];responses=[]
        with Progress(f'36EC-D {key}: perturbations',M) as progress:
            for k in range(M):
                def calculate(k=k):
                    dy=numerical.fitted_draw(eta,c,seed(self.config,row['true_network_id'],row['split'],row['replicate_id'],3,k),True)
                    b=cache.apply(dy)
                    return dict(forcing=b,response=primary['inverse']@b)
                draw=self.cached(Path('checkpoints')/key/'perturb'/f'{k:04}.pkl',calculate)
                forcing.append(draw['forcing']);responses.append(draw['response']);progress.update()
                if (k+1)%25==0:self.heartbeat('stochastic_perturbations',dataset_id=key,done=k+1,total=M)
        return np.array(forcing),np.array(responses),c

    def bootstrap(self,row,primary,C,truths):
        key=row['dataset_id'];data=self.data(row,C,truths)
        model=checkpoint_load(self.root/'checkpoints'/key/'fit.pkl',self.digest)['model']
        c=numerical.context_from_model(model,data);eta=primary['eta'];results=[]
        for k in range(self.config['bootstrap_refits']):
            bseed=seed(self.config,row['true_network_id'],'development',0,4,k)
            # Regeneration is seed-identical; completed refits are not repeated.
            y=numerical.fitted_draw(eta,c,bseed)
            fit=self.fit(dict(data,y=y),f'{key}/bootstrap_{k:03}',bseed,model)
            results.append(dict(index=k,seed=bseed,valid=fit['valid'],n_iter=fit['n_iter'],
                wall_seconds=fit['wall_seconds'],eta=fit['eta']))
            self.heartbeat('bootstrap_refits',dataset_id=key,done=k+1,total=self.config['bootstrap_refits'])
        return results

    def covariance(self,row,primary,C,truths,M,precomputed=None):
        if not primary['valid']:return primary
        path=Path('artifacts')/(row['dataset_id']+'_uq.pkl')
        def calculate():
            forcing,responses,c=precomputed if precomputed is not None else self.forcing(row,primary,C,truths,M)
            Sigma,V=numerical.perturbation_covariance(forcing[:M],responses[:M],c)
            projection,edge=numerical.projection_checks(primary['G'],primary['inverse'],Sigma,V,c)
            identity=numerical.relative_error(primary['inverse']@Sigma@primary['inverse'].T,V)
            summary=dict(M=M,mean_forcing_norm=float(np.linalg.norm(forcing[:M].mean(axis=0))),
                mean_response_norm=float(np.linalg.norm(responses[:M].mean(axis=0))),
                mean_response_over_RMS=float(np.linalg.norm(responses[:M].mean(axis=0))/
                    max(np.sqrt(np.mean(np.sum(responses[:M]**2,axis=1))),1e-30)),
                full_covariance_identity_error=identity)
            return dict(primary,EA_covariance=V,projection=projection,edge_covariance=edge,
                covariance_summary=numerical.covariance_summary(V,c),perturbation_summary=summary,
                valid=bool(identity<=1e-10 and all(r['passed'] for r in projection)),context=c)
        return self.cached(path,calculate)


def _signal_stop(signum,frame):
    global STOP_REQUESTED
    STOP_REQUESTED=True
    if ACTIVE_ROOT is not None:(ACTIVE_ROOT/'STOP').touch()


def status(root=OUTPUT):
    root=Path(root)
    if not root.exists():return dict(status='not_started',results_directory=str(root))
    result=dict(status='prepared')
    for name in ('runtime.json','_COMPLETED.json'):
        if (root/name).exists():result.update(json.loads((root/name).read_text()))
    result['primary_results_saved']=len(list((root/'artifacts').glob('*_primary.pkl')))
    result['UQ_results_saved']=len(list((root/'artifacts').glob('*_uq.pkl')))
    result['bootstrap_fits_saved']=len(list((root/'checkpoints').glob('*/bootstrap_*/fit.pkl')))
    result['primary_dataset_total']=60;result['bootstrap_refit_total']=900
    fit_status=[json.loads(p.read_text()) for p in (root/'checkpoints').glob('*/bootstrap_*/fit.json')]
    result['bootstrap_fits_finished']=sum(r['finished'] for r in fit_status)
    result['bootstrap_fits_valid']=sum(r['valid'] for r in fit_status)
    finished=[r['wall_seconds'] for r in fit_status if r['finished']]
    result['bootstrap_remaining_fit_seconds_estimate']=(float(np.mean(finished))*(900-len(finished)) if finished else None)
    result['bootstrap_ETA_scope']='refit component only; excludes primary Jacobian/HFD, perturbations and reporting'
    if (root/'_RUNNING.json').exists():
        from src.stats.adjoint_workflow import process_alive
        result['runner_alive']=process_alive(json.loads((root/'_RUNNING.json').read_text())['pid'])
    else:result['runner_alive']=False
    result['elapsed_scope']='accumulated active runner time; excludes time while stopped'
    result['ETA_scope']='current work-unit cap; whole-study estimate requires observed primary and bootstrap costs'
    return result


def run(config,prepare_only=False):
    global STOP_REQUESTED,ACTIVE_ROOT
    STOP_REQUESTED=False
    if 'PENDING_USER_REPLY' in (config['bias_correction_scope'],config['otherwise_unclassified_failure']):
        raise ValueError('Scientific clarification must be frozen before preparing this experiment')
    root=Path(config['results_directory'])
    if (root/'_COMPLETED.json').exists():
        existing=json.loads((root/'experiment_config.json').read_text())
        if configuration_digest(existing)!=configuration_digest(config):
            raise ValueError('Completed experiment configuration changed; historical output preserved')
        return status(root)
    study=Study(config);root=study.root;lock=root/'_RUNNING.json';ACTIVE_ROOT=root
    from src.stats.adjoint_workflow import process_alive
    if lock.exists():
        prior=json.loads(lock.read_text())
        if process_alive(prior['pid']):raise RuntimeError(f"36EC-D is already running as PID {prior['pid']}")
        lock.unlink()
    descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(descriptor,'w') as handle:json.dump(dict(pid=os.getpid()),handle)
    previous_handler=signal.signal(signal.SIGINT,_signal_stop)
    try:
        if (root/'STOP').exists():(root/'STOP').unlink()
        with reduced_guard() as counts:
            study.guard=counts
            if (root/'computational_guard.json').exists():
                prior=json.loads((root/'computational_guard.json').read_text())
                for key in counts:
                    if isinstance(counts[key],list):counts[key].extend(prior.get(key,[]))
                    else:counts[key]+=prior.get(key,0)
            C,truths,manifest,geometry=study.prepare()
            if prepare_only:
                study.heartbeat('prepared');return status(root)
            if (root/'_COMPLETED.json').exists():return status(root)
            from src.stats.reduced_estimator_uq_reporting import finish
            if not geometry['qualified']:
                return finish(study,[],[],[],[],[],{},'REDUCED_GEOMETRY_NOT_QUALIFIED')
            development=[];data_checks=[];implicit=[];mc=[];anchors={};boots={}
            for row in [r for r in manifest if r['split']=='development']:
                primary=study.primary(row,C,truths);development.append((row,primary))
                if row['anchor'] and primary['valid']:
                    dc,ic=study.derivatives(row,primary,C,truths)
                    data_checks.extend([dict(metadata(row),**r) for r in dc])
                    implicit.extend([dict(metadata(row),**r) for r in ic])
                    atomic_csv(data_checks,root/'data_jvp_validation.csv');atomic_csv(implicit,root/'implicit_refit_validation.csv')
                    if not all(r['passed'] for r in dc+ic):
                        return finish(study,[p for _,p in development],data_checks,implicit,mc,[],boots,
                            'STOCHASTIC_PERTURBATION_DERIVATION_FAILED')
                    forcing,responses,c=study.forcing(row,primary,C,truths,2000)
                    anchors[row['dataset_id']]=(forcing,responses,c)
                    center_error=primary['eta'][:80]-np.hstack(primary['truth_A']).ravel()
                    mc.extend([dict(metadata(row),**r) for r in numerical.mc_comparison(responses,c,config['mc_levels'],center_error)])
                    atomic_csv(mc,root/'perturbation_MC_convergence.csv')
                    boots[row['dataset_id']]=study.cached(Path('artifacts')/(row['dataset_id']+'_bootstrap.pkl'),
                        lambda row=row,primary=primary:study.bootstrap(row,primary,C,truths))
            M=numerical.select_mc(mc,config['mc_levels'])
            valid=[(r,p) for r,p in development if p['valid']]
            if any(sum(r['true_network_id']==n for r,p in valid)<config['minimum_valid_per_network_split'] for n in config['truth_networks']) or len(anchors)!=3:
                return finish(study,[p for _,p in development],data_checks,implicit,mc,[],boots,'REDUCED_EXPERIMENT_INCONCLUSIVE')
            if any(sum(b['valid'] for b in values)<config['minimum_valid_bootstrap'] for values in boots.values()):
                return finish(study,[p for _,p in development],data_checks,implicit,mc,[],boots,'REDUCED_EXPERIMENT_INCONCLUSIVE')
            # Bias is frozen using only the primary development estimates and truth.
            bias=development_bias(development,config['truth_networks'],config['bias_correction_scope'])
            freeze=dict(M=M,bias=bias,development_dataset_ids=[r['dataset_id'] for r,p in valid],
                confirmation_used=False,configuration_digest=study.digest)
            frozen_path=root/'development_freeze.json'
            if frozen_path.exists() and json.loads(frozen_path.read_text())!=freeze:
                raise ValueError('Development freeze changed; confirmation must never retune the method')
            atomic_json(freeze,frozen_path)
            freeze_hash=file_hash(frozen_path)
            results=[]
            for row,primary in development:
                results.append(study.covariance(row,primary,C,truths,M,anchors.get(row['dataset_id'])))
            study.heartbeat('development_frozen',selected_M=M)
            for row in [r for r in manifest if r['split']=='confirmation']:
                if file_hash(frozen_path)!=freeze_hash:raise ValueError('Development freeze modified during confirmation')
                primary=study.primary(row,C,truths)
                results.append(study.covariance(row,primary,C,truths,M))
            return finish(study,results,data_checks,implicit,mc,manifest,boots,freeze=freeze)
    except InterruptedError as error:
        study.heartbeat('stopped',message=str(error));print(str(error));return status(root)
    except BaseException as error:
        study.heartbeat('error',error=repr(error));raise
    finally:
        if study.guard is not None:atomic_json(study.guard,root/'computational_guard.json')
        signal.signal(signal.SIGINT,previous_handler)
        lock.unlink(missing_ok=True)
        ACTIVE_ROOT=None
