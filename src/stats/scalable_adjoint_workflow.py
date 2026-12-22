"""36EC-C frozen, staged many-RHS solver experiment and read-only provenance."""
import gc
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from contextlib import contextmanager
import numpy as np
import scipy
from src.ssm import vb_fixed_point_tangent as fp
from src.ssm.vb_fixed_point_adjoint import LinearizedSweep
from src.ssm.meg_leadfield_assets import file_hash
from src.stats import adjoint_workflow as historical
from src.stats.adjoint_validation import direction_pairs, discrepancy
from src.stats.adjoint_krylov import selector_rhs
from src.stats.scalable_adjoint_preconditioning import (
    block_scales, secant_matrices, polynomial_forward, MultisecantInverse, probe_stability)
from src.stats.scalable_adjoint_krylov import solve_scaled_rhs
from src.utils.adjoint_validation_guard import adjoint_guard
from src.utils.edge_uq_experiment_support import (
    atomic_json, atomic_csv, checkpoint_load, checkpoint_save, configuration_digest,
    initialize_directory, peak_ram_bytes)
from src.utils.experiment_live_progress import Progress
from src.utils.scalable_adjoint_history_repair import runtime_continuity,legacy_prefix_proof
from src.utils.scalable_adjoint_progress import WorkerProgress

OUTPUT = Path('results/experiment_36ec_c_scalable_adjoint_solver')
BASE_OUTPUT = OUTPUT
SOURCE = historical.OUTPUT
NETWORKS = historical.NETWORKS
MODULE = 'experiments.experiment_36ec_c_scalable_adjoint_solver'
OWN = ['src/stats/scalable_adjoint_preconditioning.py', 'src/stats/scalable_adjoint_krylov.py',
       'src/stats/scalable_adjoint_workflow.py', 'src/stats/scalable_adjoint_reporting.py',
       'experiments/experiment_36ec_c_scalable_adjoint_solver.py']
OWN += ['src/utils/scalable_adjoint_history_repair.py','src/utils/scalable_adjoint_progress.py']


def child_command(*arguments):
    command=[sys.executable,'-m',MODULE]
    if OUTPUT!=BASE_OUTPUT: command.append('--resume-history-repair')
    return command+list(arguments)


def select_history_repair():
    global OUTPUT
    from src.utils.scalable_adjoint_history_repair import migrate
    target=BASE_OUTPUT/'history_audit_repair'
    if not (target/'experiment_config.json').exists():
        migrate(BASE_OUTPUT,target,historical.fingerprints(OWN))
    elif not (target/'history_repair_import_manifest.json').exists():
        migrate(BASE_OUTPUT,target,historical.fingerprints(OWN))
    OUTPUT=target


class StopRequested(Exception):
    pass


def configuration():
    parent = json.loads((SOURCE/'experiment_config.json').read_text())
    completed = json.loads((SOURCE/'_COMPLETED.json').read_text())
    if completed['configuration_digest'] != configuration_digest(parent):
        raise ValueError('36EC-B completion digest mismatch')
    if completed['primary_status'] != 'ADJOINT_SOLVE_COMPUTATIONALLY_UNACCEPTABLE':
        raise ValueError('36EC-C requires the completed cost-failure diagnosis from 36EC-B')
    protected = dict(parent['protected_inputs'])
    paths = [p for p in SOURCE.rglob('*') if p.is_file() and p.suffix != '.tmp']
    paths += list(parent['implementation_hashes'])
    protected.update(historical.fingerprints(paths))
    return dict(experiment='36EC-C', results_directory=str(OUTPUT), parent_digest=configuration_digest(parent),
        protected_inputs=protected, implementation_hashes=historical.fingerprints(OWN),
        numerical_environment=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__),
        development_networks=list(NETWORKS), confirmation_data_loaded=False, BLAS_threads=1,
        dtype='float64', production_dimension=2460, physical_state='A,B,Q,alpha',
        GMRES=dict(restart=40,max_iterations=400,internal_rtol=1e-10,true_residual_tolerance=1e-8),
        GCROT=dict(maximum_new_inner_vectors_per_cycle=40,maximum_inner_iterations_per_RHS=400,
                   truncate='oldest', persistent_CU=True, discard_solution_pseudovector=True),
        scaling_floor=1e-12, multisecant_lengths=[10,20,40], SVD_relative_cutoff=1e-8,
        recycle_dimensions=[10,20], operator_regression_tolerance=1e-9, tiny_scaling_tolerance=1e-10,
        dual_tolerance=1e-8, amplification_limit=1e8, roundoff_sensitivity_limit=1e-6,
        stability_authorization='User froze amplification >1e8 or roundoff sensitivity >1e-6 rejection; no clipping',
        material_operator_reduction=.20, maximum_RAM_increase=.25, synergy_percentage_points=.10,
        indistinguishable_calls_fraction=.05, median_edge_cost_max=50., q90_edge_cost_max=100.,
        early_stop=dict(first_completed_edges=3,median_cost_above=250.,operator_reduction_below=.20),
        stage_C_sequence='first three edges per network in exact 36EC-B audit order',
        screening_order='Stage A/B ordinary-null network order, then forensic; Stage C network then audit order',
        precondition_orientation='GMRES left inverse; SciPy GCROT right inverse; true physical residual for both',
        setup_allocation='shared diagnostics per network; method-specific setup once; allocate equally across observed edges',
        screening_resume='nonrecycled RHS reusable; recycling full stage extends the screening prefix without resetting',
        seeds=dict(probes=360430, tiny=360431), optional_ablations=False, block_GMRES=False,
        local_history='most recent 42 states, no early history or secant-error rejection',
        new_inference=False, future_estimating_function_experiment='36EC-D')


def load_config():
    return json.loads((OUTPUT/'experiment_config.json').read_text())


def verify(config):
    environment=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__)
    if config['numerical_environment'] != environment:
        raise ValueError('Numerical environment mismatch; refusing resume')
    checks={p:Path(p).is_file() and file_hash(p)==h for p,h in config['protected_inputs'].items()}
    own={p:Path(p).is_file() and file_hash(p)==h for p,h in config['implementation_hashes'].items()}
    value=dict(all_protected_inputs_unchanged=all(checks.values()),implementation_matches=all(own.values()),
               historical_files_written=False,confirmation_data_loaded=False,files=checks,own_files=own)
    atomic_json(value,OUTPUT/'noninterference_verification.json')
    if not value['all_protected_inputs_unchanged'] or not value['implementation_matches']:
        raise ValueError('Frozen source or implementation mismatch; refusing resume')
    return value


def cached(name, digest, calculate):
    path=OUTPUT/f'checkpoints/{name}.pkl'
    result=checkpoint_load(path,digest)
    if result is None:
        result=calculate(); checkpoint_save(result,path,digest)
    return result


def bundle(n, config):
    if n not in NETWORKS:
        raise ValueError('Development networks only')
    parent=json.loads((SOURCE/'experiment_config.json').read_text())
    return checkpoint_load(historical.SOURCE/f'artifacts/input_{n}.pkl',parent['parent_digest'])


def panel(config):
    return checkpoint_load(SOURCE/'checkpoints/edge_panel.pkl',config['parent_digest'])


def history_audit(n, b):
    """Conservative chronological proof from protected archive and continuation log."""
    from src.stats.fixed_point_jvp_workflow import model_vector
    parent=json.loads((historical.SOURCE/'experiment_config.json').read_text())
    source=next(s for s in parent['sources'] if s['true_network_id']==n)
    start=time.perf_counter()
    saved=checkpoint_load(source['base_path'],source['base_digest']); model=saved['model']
    loading=time.perf_counter()-start; start=time.perf_counter()
    names=('A_mean_history_','B_matrices_history_','Q_history_','alpha_mean_history_',
           'rescaling_history_','Q_candidate_history_','spectral_radius_before_rescaling_history_')
    lengths={name:len(getattr(model,name,[])) for name in names}
    count=model.n_iter_; first=max(0,count-42)
    matches=all(length==count for length in lengths.values())
    final_matches=np.array_equal(model_vector(model),b['eta']) and np.array_equal(model_vector(model,-2),b['previous'])
    fixed_matches=all(np.array_equal(getattr(model,key),b['context'][key]) for key in ('C','R'))
    fixed_matches &= all(getattr(model,key)==b['context'][key] for key in
        ('a0','b0','diagonal_prior_precision','posterior_jitter','Q_shrinkage_rho','Q_update_damping','Q_floor_mode','Q_floor_value'))
    fixed_matches &= (model.estimate_B and model.estimate_Q and model.effective_B_ridge==0 and
        model.Q_update_mode=='diag_shrink_scalar' and model.include_A_posterior_uncertainty_in_Q)
    # Legacy extension metadata lacks bounds. Accept it only with exact,
    # hash-pinned original history/prefix and immutable continuation-code proof.
    proof=legacy_prefix_proof(n,source,saved)
    continuity=runtime_continuity(saved['runtime'],count,proof['verified'])
    rescaled=any(model.rescaling_history_[first:])
    margins=np.asarray(model.spectral_radius_before_rescaling_history_[first:])
    branch_ok=not rescaled and bool(np.all(abs(margins-.98)>1e-8))
    # Invert the shrinkage on saved candidate Q to prove the raw floor was inactive.
    for q in model.Q_candidate_history_[first:]:
        diagonal=np.diag(q) if np.ndim(q)==2 else np.asarray(q)
        rho=model.Q_shrinkage_rho
        raw=(diagonal-rho*np.mean(diagonal))/(1-rho)
        branch_ok &= bool(np.min(raw)>1e-10+1e-12)
    qualified=bool(matches and final_matches and fixed_matches and continuity and branch_ok and model.converged_)
    states=np.stack([model_vector(model,k) for k in range(first,count)]) if matches else np.empty((0,len(b['eta'])))
    S,Y=secant_matrices(states) if qualified else (np.empty((len(b['eta']),0)),np.empty((len(b['eta']),0)))
    audit=dict(network=n,source=source['base_path'],source_digest=source['base_digest'],qualified=qualified,
        history_lengths=json.dumps(lengths),final_iteration=count,first_state_iteration=first+1,
        last_state_iteration=count,available_secants=S.shape[1],all_histories_complete=matches,
        final_and_penultimate_state_match=final_matches,hyperparameters_C_R_match=bool(fixed_matches),
        runtime_continuity=bool(continuity),local_smooth_branch=bool(branch_ok),
        legacy_extension_proof=json.dumps(proof),
        continuation_regime='same in-place production map; 600->1200 changes cap only',
        data_provenance='protected 36EC-A source manifest and 36C continuation lineage; same paired y,u and C,R',
        excluded_missing_history=False,refitting=False,history_loading_seconds=loading,
        secant_construction_seconds=time.perf_counter()-start)
    del model,saved; gc.collect()
    return dict(audit=audit,S=S,Y=Y,states=states)


def secant_diagnostics(eta,c,h,D,n,config,digest):
    """Shared chronological validation and low-rank descriptive diagnostics."""
    quality=[];manifest=[];spectra=[];correlations=[]
    if h['audit']['qualified']:
        with Progress(f'36EC-C {n}: validate historical secants',h['S'].shape[1]) as progress:
            for k,(s,y) in enumerate(zip(h['S'].T,h['Y'].T)):
                check_stop()
                def validate(s=s,y=y):
                    t=time.perf_counter(); Gs=fp.jvp_F(eta,s,c)
                    return dict(error=float(np.linalg.norm(Gs-y)/max(1.,np.linalg.norm(y))),
                        relative_to_y=float(np.linalg.norm(Gs-y)/max(np.linalg.norm(y),1e-300)),
                        seconds=time.perf_counter()-t)
                value=cached(f'secant_{n}_{k}',digest,validate)
                atomic_json(dict(stage='secant_validation',network=n,completed=k+1,total=h['S'].shape[1],
                    updated_unix_seconds=time.time()),OUTPUT/'progress.json')
                iteration=h['audit']['first_state_iteration']+k
                quality.append(dict(network=n,secant_index=k,first_iteration=iteration,**value))
                manifest.append(dict(network=n,secant_index=k,eta_k=iteration,eta_k1=iteration+1,eta_k2=iteration+2,
                    s_norm=float(np.linalg.norm(s)),y_norm=float(np.linalg.norm(y)),retained_chronologically=True))
                progress.update()
        for m in config['multisecant_lengths']:
            if h['S'].shape[1]<m: continue
            for coordinates,diagonal in [('physical',np.ones_like(D)),('scaled',D)]:
                for name,matrix in [('S',h['S'][:,-m:]/diagonal[:,None]),('Y',h['Y'][:,-m:]/diagonal[:,None])]:
                    singular=np.linalg.svd(matrix,compute_uv=False)
                    for j,value in enumerate(singular):
                        spectra.append(dict(network=n,m=m,coordinates=coordinates,matrix=name,index=j,
                            singular_value=float(value),retained=bool(value>=1e-8*singular[0])))
                    normalized=matrix/np.maximum(np.linalg.norm(matrix,axis=0),1e-300)
                    corr=normalized.T@normalized
                    correlations.extend(dict(network=n,m=m,coordinates=coordinates,matrix=name,column_i=i,column_j=j,
                        correlation=float(corr[i,j])) for i in range(m) for j in range(i+1,m))
    return quality,manifest,spectra,correlations


def prepare_network(n, config, digest):
    b=bundle(n,config); eta,c=b['eta'],b['context']; start=time.perf_counter()
    h=cached(f'history_{n}',digest,lambda:history_audit(n,b))
    D,scales=block_scales(eta,c)
    operator_rows=[]; transformed=[]; responses=[]; quality=[]; manifest=[]; spectra=[]; correlations=[]
    previous_secants=sum(v['seconds'] for path in (OUTPUT/'checkpoints').glob(f'secant_{n}_*.pkl')
        if (v:=checkpoint_load(path,digest)) is not None)
    with adjoint_guard() as guard:
        L=LinearizedSweep(eta,c)
        pairs=direction_pairs(c,n)
        for name,v,w,_,_ in [pairs[0],pairs[-1]]:
            Gv=fp.jvp_F(eta,v,c); GTw=L.vjp_F(w)
            err=discrepancy(float(w@Gv),float(GTw@v))
            operator_rows.append(dict(network=n,direction=name,error=err,passed=err<=1e-9))
        if not all(r['passed'] for r in operator_rows):
            return dict(network=n,scales=scales,D=D,operator_regression=operator_rows,
                equilibration_validation=[],block_responses=[],secant_quality=[],secant_manifest=[],
                secant_spectra=[],secant_correlations=[],dual=[],history_audit=h['audit'],guard=guard,
                diagnostic_seconds=time.perf_counter()-start,linearization_cache_bytes=L.cache_bytes)
        for name,v,w,_,_ in [pairs[0],pairs[-1]]:
            actual=D*L.vjp_F(w/D)
            expected=D*(w/D-L.vjp_T(w/D))
            err=float(np.linalg.norm(actual-expected)/max(1.,np.linalg.norm(expected)))
            transformed.append(dict(network=n,check='production_similarity_'+name,relative_error=err,passed=err<=1e-10))
        # Fixed block directions from the original 36EC-A seed/conventions.
        directions=historical.ea.directions(c,n,360220)
        blocks=fp.layout(c)['blocks']
        for input_name,direction_name in [('A','A_EDGE_DIRECTION'),('B','B_ONLY_DIRECTION'),
                                          ('Q','Q_ONLY_DIRECTION'),('alpha','ALPHA_ONLY_DIRECTION')]:
            v=directions[direction_name]
            raw=fp.jvp_T(eta,v,c)
            scaled=fp.jvp_T(eta,D*v,c)/D
            for output_name,block in blocks.items():
                a,z=block['start'],block['stop']
                responses.append(dict(network=n,input_block=input_name,output_block=output_name,
                    physical_response_norm=float(np.linalg.norm(raw[a:z])),
                    transformed_response_norm=float(np.linalg.norm(scaled[a:z]))))
        quality,manifest,spectra,correlations=secant_diagnostics(eta,c,h,D,n,config,digest)
        dual=[]
        for name in ('A_EDGE_DIRECTION','MIXED_BLOCK_DIRECTION'):
            v=directions[name]; dual.append((name,v,fp.jvp_F(eta,v,c)))
        cache_bytes=L.cache_bytes
        del L;gc.collect()
    return dict(network=n,scales=scales,D=D,operator_regression=operator_rows,equilibration_validation=transformed,
        block_responses=responses,secant_quality=quality,secant_manifest=manifest,secant_spectra=spectra,
        secant_correlations=correlations,dual=dual,history_audit=h['audit'],guard=guard,
        diagnostic_seconds=time.perf_counter()-start+previous_secants,linearization_cache_bytes=cache_bytes)


def extend_history_preparation(n,config,digest,prior):
    """Keep validated operator/scaling work; compute ONLY previously missing secants."""
    start=time.perf_counter();b=bundle(n,config);eta,c=b['eta'],b['context']
    h=cached(f'history_{n}',digest,lambda:history_audit(n,b));D=prior['D']
    previous=sum(checkpoint_load(path,digest)['seconds'] for path in (OUTPUT/'checkpoints').glob(f'secant_{n}_*.pkl'))
    with adjoint_guard() as guard:
        quality,manifest,spectra,correlations=secant_diagnostics(eta,c,h,D,n,config,digest)
    # Every completed secant checkpoint represents exactly one new JVP. Include
    # cached units from an interrupted preparation, without re-executing them.
    guard['JVP_calls']=len(quality)
    combined_guard={k:prior['guard'][k]+guard[k] for k in guard if k!='blocked_calls'}
    combined_guard['blocked_calls']=prior['guard']['blocked_calls']+guard['blocked_calls']
    return dict(prior,history_audit=h['audit'],secant_quality=quality,secant_manifest=manifest,
        secant_spectra=spectra,secant_correlations=correlations,guard=combined_guard,
        diagnostic_seconds=prior['diagnostic_seconds']+previous+time.perf_counter()-start)


def tiny_validation(config):
    from src.stats.adjoint_validation import reduced_validation
    reference=reduced_validation(); G=reference['G_small']; rng=np.random.default_rng(360431)
    D=np.exp(rng.uniform(-2,2,len(G))); rhs=rng.normal(size=len(G))
    z=np.linalg.solve(G.T,rhs); transformed=D[:,None]*G.T/D[None,:]
    zback=np.linalg.solve(transformed,D*rhs)/D
    err=float(np.linalg.norm(z-zback)/max(1.,np.linalg.norm(z)))
    return dict(relative_solution_error=err,passed=reference['passed'] and err<=1e-10,
                reference_dimension=len(G),production_dense_matrix=False)


def check_stop():
    if (OUTPUT/'STOP_REQUESTED.json').exists():
        raise StopRequested('Stop requested; saved safe work-unit boundary')


def strategy_key(kind,m=0,k=0):
    return kind+(f'_m{m}' if m else '')+(f'_k{k}' if k else '')


def summarize_edge(edge, strategy, rhs_results, setup_seconds, primal_seconds, peak):
    wall=sum(r['wall_seconds']+r.get('dual_seconds',0.) for r in rhs_results)
    return dict(**{k:edge[k] for k in ('network','target','source','roles')},strategy=strategy,
        RHS_count=len(rhs_results),accuracy_pass=all(r['status']=='converged' and r['maximum_dual_error']<=1e-8 for r in rhs_results),
        maximum_true_residual=max(r['true_residual'] for r in rhs_results),
        maximum_dual_error=max(r['maximum_dual_error'] for r in rhs_results),
        iterations=sum(r['iterations'] for r in rhs_results),operator_calls=sum(r['operator_calls'] for r in rhs_results),
        preconditioner_calls=sum(r['preconditioner_calls'] for r in rhs_results),
        solve_seconds=wall,setup_seconds=setup_seconds,solve_primal_equivalents=wall/primal_seconds,
        peak_RAM_bytes=peak,historical=False)


class NetworkWorker:
    """One process, one network, one cached linearization across all stages."""
    def __init__(self,n,config,digest):
        self.n,self.config,self.digest=n,config,digest
        self.b=bundle(n,config); self.D,self.scale_rows=block_scales(self.b['eta'],self.b['context'])
        self.prepared=checkpoint_load(OUTPUT/f'checkpoints/prepared_{n}.pkl',digest)
        self.L=None; self.preconditioners={}; self.setup=[]
        self.primal=checkpoint_load(SOURCE/f'checkpoints/bench_{n}_primal.pkl',config['parent_digest'])['measurement']['wall_seconds']
        self.builds=checkpoint_load(OUTPUT/f'checkpoints/cache_builds_{n}.pkl',digest) or []

    def linearization(self):
        if self.L is None:
            start=time.perf_counter(); self.L=LinearizedSweep(self.b['eta'],self.b['context'])
            self.builds.append(dict(seconds=time.perf_counter()-start,cache_bytes=self.L.cache_bytes,
                                   peak_RAM_bytes=peak_ram_bytes()))
            checkpoint_save(self.builds,OUTPUT/f'checkpoints/cache_builds_{self.n}.pkl',self.digest)
        return self.L

    def inverse(self,m):
        L=self.linearization(); D=self.D
        base_T=lambda w:D*L.polynomial_preconditioner(w/D)
        base=lambda v:polynomial_forward(L,D*v)/D
        if not m: return base_T,0.
        if m not in self.preconditioners:
            history=checkpoint_load(OUTPUT/f'checkpoints/history_{self.n}.pkl',self.digest)
            if not history['audit']['qualified'] or history['S'].shape[1]<m:
                raise ValueError('Multisecant history not qualified for requested m')
            # Small factors are persistent; building M0Y is charged once, including resumed rebuilds.
            path=OUTPUT/f'checkpoints/preconditioner_{self.n}_{m}.pkl'
            saved=checkpoint_load(path,self.digest)
            if saved is None:
                start=time.perf_counter()
                M=MultisecantInverse(history['S'][:,-m:]/D[:,None],history['Y'][:,-m:]/D[:,None],base,base_T)
                saved=dict(S=M.S,Y=M.Y,pseudoinverse=M.pseudoinverse,correction=M.correction,
                    rank=M.rank,singular_values=M.singular_values,correction_norm=M.correction_norm,
                    factorization_seconds=M.factorization_seconds,base_application_seconds=M.base_application_seconds,
                    setup_seconds=time.perf_counter()-start,storage_bytes=M.storage_bytes)
                checkpoint_save(saved,path,self.digest)
            def apply(w):
                return base_T(w)+saved['pseudoinverse'].T@(saved['correction'].T@w)
            self.preconditioners[m]=(apply,saved)
        apply,saved=self.preconditioners[m]
        return apply,saved['setup_seconds']

    def strategy(self,kind,m,k,edges):
        key=strategy_key(kind,m,k); n=self.n; config=self.config; digest=self.digest
        operator_digest=configuration_digest(dict(configuration_digest=digest,network=n,strategy=key,
            eta_hash=file_hash(historical.SOURCE/f'artifacts/input_{n}.pkl'),scales=self.D.tolist(),m=m,k=k))
        results=[]
        completed=[checkpoint_load(OUTPUT/f"checkpoints/edge_{key}_{n}_{e['target']}_{e['source']}.pkl",digest) for e in edges]
        if all(e is not None for e in completed):
            return dict(strategy=key,network=n,status='completed_requested_sequence',edges=completed)
        atomic_json(dict(stage='worker_setup',network=n,strategy=key,status='running',updated_unix_seconds=time.time()),OUTPUT/'progress.json')
        precondition,method_setup=self.inverse(m)
        stability=cached(f'probes_{n}_{key}',digest,lambda:self.probes(key,precondition,m))
        if not all(r['passed'] for r in stability if r['strategy']==key):
            return dict(strategy=key,network=n,status='PRECONDITIONER_NUMERICAL_STABILITY_FAILURE',edges=[])
        for edge in edges:
            check_stop()
            i,j=edge['target'],edge['source']
            tag=f'{key}_{n}_{i}_{j}'
            cached_edge=checkpoint_load(OUTPUT/f'checkpoints/edge_{tag}.pkl',digest)
            if cached_edge is not None:
                results.append(cached_edge);continue
            R=selector_rhs(self.b['context'],i,j); states=[]
            for lag in range(5):
                path=OUTPUT/f'checkpoints/rhs_{tag}_{lag}.pkl'
                saved=checkpoint_load(path,digest)
                if saved is not None and saved['done']:
                    if 'maximum_dual_error' not in saved:
                        self.finish_rhs(saved,R[:,lag])
                        checkpoint_save(saved,path,digest)
                    if k:
                        checkpoint_save(dict(operator_digest=operator_digest,CU=saved['CU']),
                            OUTPUT/f'checkpoints/recycle_{n}_{key}.pkl',digest)
                    states.append(saved);continue
                recycle=checkpoint_load(OUTPUT/f'checkpoints/recycle_{n}_{key}.pkl',digest) if k else None
                L=self.linearization()
                initial=0 if saved is None else saved['iterations']
                warm=checkpoint_load(SOURCE/f'checkpoints/bench_{n}_VJP.pkl',config['parent_digest'])['measurement']['warm_VJP_wall_seconds']
                atomic_json(dict(stage='solve',network=n,strategy=key,target=i,source=j,lag=lag+1,
                    iterations=initial,iteration_cap=400,true_residual=saved['true_residual'] if saved else 1.,
                    wall_seconds=saved['wall_seconds'] if saved else 0.,status='running',updated_unix_seconds=time.time()),OUTPUT/'progress.json')
                with Progress(f'36EC-C {n} {key} {j}->{i} lag {lag+1}/5',400,initial=initial,seconds_per_unit=warm,
                              stream=io.StringIO() if os.environ.get('EXPERIMENT_36EC_C_PARENT_PROGRESS') else None,
                              heartbeat=not bool(os.environ.get('EXPERIMENT_36EC_C_PARENT_PROGRESS'))) as progress:
                    def persist(s):
                        s['peak_RAM_bytes']=max(s.get('peak_RAM_bytes',0),peak_ram_bytes())
                        checkpoint_save(s,path,digest)
                        atomic_json(dict(stage='solve',network=n,strategy=key,target=i,source=j,lag=lag+1,
                            iterations=s['iterations'],iteration_cap=400,true_residual=s['true_residual'],
                            status=s['status'],wall_seconds=s['wall_seconds'],updated_unix_seconds=time.time()),OUTPUT/'progress.json')
                        check_stop()
                    state=solve_scaled_rhs(L.vjp_F,R[:,lag],self.D,precondition,config['GMRES'],
                        operator_digest,k,resume=saved,recycle=recycle,save=persist,
                        progress=lambda s:progress.update(s['iterations']-progress.done))
                    if state['status']=='converged': progress.total=state['iterations'];progress.render()
                self.finish_rhs(state,R[:,lag])
                checkpoint_save(state,path,digest)
                # Recover CU from completed RHS on resume as well: transaction order is RHS then recycle.
                if k:
                    checkpoint_save(dict(operator_digest=operator_digest,CU=state['CU']),
                        OUTPUT/f'checkpoints/recycle_{n}_{key}.pkl',digest)
                states.append(state)
            peak=max([peak_ram_bytes(),*[s['peak_RAM_bytes'] for s in states]])
            summary=summarize_edge(edge,key,states,method_setup,self.primal,peak)
            summary['primal_seconds']=self.primal
            summary['shared_setup_seconds']=self.prepared['diagnostic_seconds']+sum(b['seconds'] for b in self.builds)
            summary['retained_rank']=self.preconditioners[m][1]['rank'] if m else 0
            checkpoint_save(summary,OUTPUT/f'checkpoints/edge_{tag}.pkl',digest)
            results.append(summary)
        return dict(strategy=key,network=n,status='completed_requested_sequence',edges=results)

    def finish_rhs(self,state,rhs):
        start=time.perf_counter(); dual=[]
        for name,v,Gv in self.prepared['dual']:
            left=float(state['z']@Gv);right=float(rhs@v)
            dual.append(dict(direction=name,error=discrepancy(left,right)))
        state['dual']=dual;state['maximum_dual_error']=max(d['error'] for d in dual)
        state['dual_seconds']=time.perf_counter()-start

    def probes(self,key,precondition,m):
        rng=np.random.default_rng(360430+self.n); vectors=[rng.normal(size=len(self.D)) for _ in range(3)]
        start=time.perf_counter()
        rows=probe_stability(precondition,vectors,self.config['amplification_limit'],self.config['roundoff_sensitivity_limit'])
        for row,r in zip(rows,vectors):
            physical_rhs=r/self.D;z=precondition(r)/self.D
            row.update(network=self.n,strategy=key,m=m,
                inverse_quality=float(np.linalg.norm(self.linearization().vjp_F(z)-physical_rhs)/np.linalg.norm(physical_rhs)))
        if key=='EQ_POLY':
            # Similarity transforms preserve the physical polynomial action:
            # D^-1 [D M0.T D^-1] r = M0.T (D^-1 r). This is the SAME
            # physical probe and inverse-quality measurement, with no new solve.
            physical_vectors=[r/self.D for r in vectors]
            physical=probe_stability(self.linearization().polynomial_preconditioner,physical_vectors,
                self.config['amplification_limit'],self.config['roundoff_sensitivity_limit'])
            for original,scaled,r in zip(physical,rows,vectors):
                z=self.linearization().polynomial_preconditioner(r/self.D)
                error=float(np.linalg.norm(z-precondition(r)/self.D)/max(1.,np.linalg.norm(z)))
                original.update(network=self.n,strategy='POLY',m=0,inverse_quality=scaled['inverse_quality'],
                    similarity_action_relative_error=error,diagnostic_seconds=0.,
                    measured_or_derived='physical amplification measured; inverse-quality shared via verified similarity action')
                scaled['passed'] &= error<=1e-10
            elapsed=time.perf_counter()-start
            for row in rows: row['diagnostic_seconds']=elapsed/len(rows)
            rows+=physical
        else:
            elapsed=time.perf_counter()-start
            for row in rows: row['diagnostic_seconds']=elapsed/len(rows)
        return rows


def worker_loop(n):
    config=load_config();digest=configuration_digest(config)
    with network_worker_lock(n):
        worker=NetworkWorker(n,config,digest)
        with adjoint_guard() as guard:
            try:
                for line in sys.stdin:
                    request=json.loads(line)
                    if request['action']=='exit': break
                    try:
                        value=worker.strategy(request['kind'],request['m'],request['k'],request['edges'])
                        print(json.dumps(value),flush=True)
                    except StopRequested as exc:
                        print(json.dumps(dict(stopped=True,reason=str(exc))),flush=True);break
            finally:
                old=checkpoint_load(OUTPUT/f'checkpoints/worker_guard_{n}.pkl',digest) or []
                checkpoint_save(old+[guard],OUTPUT/f'checkpoints/worker_guard_{n}.pkl',digest)


def check_running_workers():
    for path in OUTPUT.glob('worker_*.lock'):
        saved=json.loads(path.read_text())
        if historical.process_alive(saved['pid']):
            raise RuntimeError(f"Network worker {saved['network']} is still active (PID {saved['pid']}); wait for its safe restart boundary before resuming")


@contextmanager
def network_worker_lock(n):
    path=OUTPUT/f'worker_{n}.lock'
    if path.exists():
        saved=json.loads(path.read_text())
        if historical.process_alive(saved['pid']): raise RuntimeError(f'Network {n} already has an active worker')
        path.unlink()
    with path.open('x',encoding='utf8') as handle:
        json.dump(dict(network=n,pid=os.getpid()),handle)
    try: yield
    finally:
        if path.exists() and json.loads(path.read_text())['pid']==os.getpid(): path.unlink()


class WorkerPool:
    def __init__(self): self.processes={}

    def request(self,n,kind,m,k,edges):
        if n not in self.processes:
            env={**os.environ,'EXPERIMENT_36EC_C_PARENT_PROGRESS':'1'}
            with (OUTPUT/f'worker_{n}.log').open('a',encoding='utf8') as log:
                self.processes[n]=subprocess.Popen(child_command('--worker',str(n)),
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1,env=env,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        process=self.processes[n]
        atomic_json(dict(stage='worker_starting',network=n,strategy=strategy_key(kind,m,k),status='running'),OUTPUT/'progress.json')
        process.stdin.write(json.dumps(dict(action='solve',kind=kind,m=m,k=k,edges=edges))+'\n');process.stdin.flush()
        with WorkerProgress(OUTPUT/'progress.json',f'36EC-C {n}'):
            response=process.stdout.readline()
        if not response: raise RuntimeError(f'Network worker {n} exited with code {process.poll()}; see {OUTPUT / f"worker_{n}.log"}')
        result=json.loads(response)
        if result.get('stopped'): raise StopRequested(result['reason'])
        return result

    def close(self):
        for p in self.processes.values():
            try:
                p.stdin.write('{"action":"exit"}\n');p.stdin.flush();p.stdin.close()
            except (BrokenPipeError,OSError): pass
        for p in self.processes.values():
            try:
                p.wait(timeout=55)
                if p.stdout is not None: p.stdout.close()
            except subprocess.TimeoutExpired:
                # A stop file makes an active worker exit at its next atomic restart.
                # Leave its saved boundary intact; do not terminate numeric work.
                pass


def dominated(rows, references, config):
    """Frozen first-three-edge rule; never use accuracy failures as speed wins."""
    if len(rows)<3 or not all(r['accuracy_pass'] for r in rows[:3]): return False
    first=rows[:3]
    reference=[references[(r['network'],r['target'],r['source'])] for r in first]
    cost=np.median([r['solve_primal_equivalents']+
        (r.get('setup_seconds',0.)+r.get('shared_setup_seconds',0.))/r.get('primal_seconds',1.)/
        sum(e['network']==r['network'] for e in first) for r in first])
    reduction=1-np.median([r['operator_calls'] for r in first])/np.median([r['operator_calls'] for r in reference])
    rule=config['early_stop']
    return bool(cost>rule['median_cost_above'] and reduction<rule['operator_reduction_below'])


def screen(pool,kind,m,k,edges,config,digest,references,stage=''):
    key=strategy_key(kind,m,k); rows=[]
    path=OUTPUT/f'checkpoints/screen_{key}{stage}.pkl'
    prior=checkpoint_load(path,digest)
    if prior is not None: return prior
    for edge in edges:
        result=pool.request(edge['network'],kind,m,k,[edge])
        if result['status']=='PRECONDITIONER_NUMERICAL_STABILITY_FAILURE':
            value=dict(strategy=key,status=result['status'],edges=rows);break
        rows.extend(result['edges'])
        for row in rows:
            prepared=checkpoint_load(OUTPUT/f"checkpoints/prepared_{row['network']}.pkl",digest)
            builds=checkpoint_load(OUTPUT/f"checkpoints/cache_builds_{row['network']}.pkl",digest) or []
            row['shared_setup_seconds']=prepared['diagnostic_seconds']+sum(b['seconds'] for b in builds)
        if dominated(rows,references,config):
            value=dict(strategy=key,status='COMPUTATIONALLY_DOMINATED_SCREENING',edges=rows);break
    else: value=dict(strategy=key,status='completed',edges=rows)
    value['stage']=stage or 'initial'
    checkpoint_save(value,path,digest)
    return value


def select_candidate(candidates,parameter,recycling=False):
    eligible=[c for c in candidates if c['edges'] and all(e['accuracy_pass'] for e in c['edges'])]
    if not eligible: return None
    common=set.intersection(*[set((e['network'],e['target'],e['source']) for e in c['edges']) for c in eligible])
    if not common: return None
    def comparison_edges(c):
        return [e for e in c['edges'] if (e['network'],e['target'],e['source']) in common]
    def metrics(c):
        edges=comparison_edges(c); calls=[e['operator_calls'] for e in edges]
        if recycling:
            # Every RHS except each network's first is marginal, including later edges.
            rhs=[]
            cfg=load_config();digest=configuration_digest(cfg)
            for e in edges:
                for lag in range(5):
                    r=checkpoint_load(OUTPUT/f"checkpoints/rhs_{c['strategy']}_{e['network']}_{e['target']}_{e['source']}_{lag}.pkl",digest)
                    rhs.append((e['network'],r['operator_calls']))
            seen=set(); marginal=[]
            for n,count in rhs:
                if n in seen: marginal.append(count)
                seen.add(n)
            return (float(np.median(marginal)),sum(calls),sum(e['solve_primal_equivalents'] for e in edges),max(e['peak_RAM_bytes'] for e in edges))
        return (float(np.median(calls)),float(np.median([e['solve_primal_equivalents'] for e in edges])),
                sum(e['setup_seconds'] for e in edges),max(e.get('retained_rank',0) for e in edges),max(e['peak_RAM_bytes'] for e in edges))
    best=min(eligible,key=metrics)
    metric=lambda c:sum(e['operator_calls'] for e in comparison_edges(c)) if recycling else np.median([e['operator_calls'] for e in comparison_edges(c)])
    near=[c for c in eligible if abs(metric(c)-metric(best))/max(metric(best),1)<.05]
    chosen=min(near,key=lambda c:c[parameter])
    return dict(selected=chosen[parameter],strategy=chosen['strategy'],screening_status=chosen['status'],common_comparison_edges=len(common),
        candidate_metrics=[dict(strategy=c['strategy'],metrics=list(metrics(c)),parameter=c[parameter]) for c in eligible],
        note='Frozen 5% tie rule; numerically correct early-stopped candidate can supply preconditioner to a distinct recycling strategy')


def status():
    for name in ('_COMPLETED.json','progress.json','RUNNING.lock'):
        p=OUTPUT/name
        if p.exists(): print(name+': '+p.read_text())
    for path in OUTPUT.glob('worker_*.lock'):
        saved=json.loads(path.read_text())
        print(path.name+': '+json.dumps(dict(**saved,active=historical.process_alive(saved['pid']))))


def complete(config, primary_status):
    digest=configuration_digest(config)
    hashes=historical.fingerprints([p for p in OUTPUT.iterdir() if p.is_file() and p.name not in
        ('_COMPLETED.json','RUNNING.lock','progress.json','STOP_REQUESTED.json')])
    atomic_json(dict(status='completed',configuration_digest=digest,primary_status=primary_status,output_hashes=hashes),OUTPUT/'_COMPLETED.json')
    atomic_json(dict(stage='completed',primary_status=primary_status),OUTPUT/'progress.json')


def run(prepare_only=False,verify_only=False):
    from src.stats.scalable_adjoint_reporting import write_documents,write_preparation,write_results,reference_edges
    print('36EC-C | CPU float64 | one BLAS thread | frozen 36EC-A/B operators',flush=True)
    if OUTPUT==BASE_OUTPUT and (BASE_OUTPUT/'_STOPPED_FOR_HISTORY_REPAIR.json').exists():
        raise RuntimeError('This run was stopped for an audited repair; resume with --resume-history-repair')
    check_running_workers()
    config=load_config() if (OUTPUT/'experiment_config.json').exists() else configuration()
    root,digest=initialize_directory(config)
    lock=root/'RUNNING.lock'
    if lock.exists():
        if historical.process_alive(json.loads(lock.read_text())['pid']):
            raise RuntimeError('36EC-C already running; use --status')
        lock.unlink()
    with lock.open('x',encoding='utf8') as handle:
        json.dump(dict(pid=os.getpid(),started_unix_seconds=time.time()),handle)
    pool=WorkerPool()
    try:
        verify(config)
        if (root/'_COMPLETED.json').exists():
            marker=json.loads((root/'_COMPLETED.json').read_text())
            if marker['configuration_digest']!=digest: raise ValueError('Completion configuration mismatch')
            for path,expected in marker['output_hashes'].items():
                if not Path(path).is_file() or file_hash(path)!=expected: raise ValueError('Completed output hash mismatch: '+path)
            print('36EC-C already completed; see decision_summary.csv',flush=True);return
        write_documents(config)
        if verify_only: return
        stop=root/'STOP_REQUESTED.json'
        if stop.exists(): stop.unlink()
        edges=panel(config); atomic_csv(edges,root/'edge_audit_manifest.csv')
        for n in NETWORKS:
            check_stop()
            path=root/f'checkpoints/prepared_{n}.pkl'
            if checkpoint_load(path,digest) is None:
                subprocess.run(child_command('--prepare-network',str(n)),check=True)
            check_stop()
            current=checkpoint_load(path,digest)
            if not all(r['passed'] for r in current['operator_regression']):
                primary='36ECB_OPERATOR_REGRESSION_FAILURE'
                atomic_json(dict(passed=False,network=n,rows=current['operator_regression']),root/'36ecb_operator_regression.json')
                atomic_csv([dict(primary_status=primary,recommendation='INVESTIGATE_FROZEN_OPERATOR_REGRESSION')],root/'decision_summary.csv')
                (root/'execution_report.md').write_text(primary+'\nTerminated immediately; no solver or further operator evaluation.\n',encoding='utf8')
                complete(config,primary)
                return
        tiny=cached('tiny_validation',digest,lambda:tiny_validation(config))
        prepared=[checkpoint_load(root/f'checkpoints/prepared_{n}.pkl',digest) for n in NETWORKS]
        write_preparation(config,prepared,tiny)
        if not all(r['passed'] for p in prepared for r in p['operator_regression']):
            write_results(config,[],{},'36ECB_OPERATOR_REGRESSION_FAILURE');return
        if not tiny['passed'] or not all(r['passed'] for p in prepared for r in p['equilibration_validation']):
            raise ValueError('Equilibration regression failed; refusing production solves')
        atomic_json(dict(status='prepared',configuration_digest=digest,production_solves_started=False),root/'_PREPARED.json')
        if prepare_only:
            atomic_json(dict(stage='prepared',next='staged_solver_screening'),root/'progress.json')
            print('36EC-C preparation passed; staged solves pending',flush=True);return
        references=reference_edges(config); refmap={(e['network'],e['target'],e['source']):e for e in references}
        ordinary=[e for e in edges if e['baseline']]
        forensic=next(e for e in edges if 'forensic_target13' in e['roles'])
        sequence=[e for n in NETWORKS for e in [x for x in edges if x['network']==n][:3]]
        screens=[]; selections={}
        stageA=screen(pool,'EQ_POLY',0,0,ordinary,config,digest,refmap);screens.append(stageA)
        history_ok=all(p['history_audit']['qualified'] for p in prepared)
        m_candidates=[]
        if history_ok:
            for m in config['multisecant_lengths']:
                if not all(p['history_audit']['available_secants']>=m for p in prepared): continue
                c=screen(pool,'EQ_MSEC',m,0,ordinary+[forensic],config,digest,refmap)
                c['m']=m;m_candidates.append(c);screens.append(c)
        selection=select_candidate(m_candidates,'m')
        selections['multisecant']=selection
        atomic_json(selection or dict(selected=None,reason='No numerically qualified historical candidate'),root/'multisecant_selection.json')
        selected_m=selection['selected'] if selection else 0
        # A prefix may be extended later. Screen records use separate names so a
        # Stage A ordinary-null sample never masquerades as the Stage C prefix.
        for kind,m in [('EQ_POLY',0)]+([('EQ_MSEC',selected_m)] if selected_m else []):
            old=next((s for s in screens if s['strategy']==strategy_key(kind,m,0)),None)
            if old is None or old['status']!='COMPUTATIONALLY_DOMINATED_SCREENING':
                stageC=screen(pool,kind,m,0,sequence,config,digest,refmap,stage='_stageC')
                screens.append(stageC)
        for kind,m in [('EQ_POLY_RECYCLE',0)]+([('EQ_MSEC_RECYCLE',selected_m)] if selected_m else []):
            candidates=[]
            for k in config['recycle_dimensions']:
                c=screen(pool,kind,m,k,sequence,config,digest,refmap);c['k']=k
                candidates.append(c);screens.append(c)
            selections[kind]=select_candidate(candidates,'k',recycling=True)
        atomic_json({k:v for k,v in selections.items() if k!='multisecant'},root/'recycling_selection.json')
        chosen=[('EQ_POLY',0,0)]+([('EQ_MSEC',selected_m,0)] if selected_m else [])
        for kind in ('EQ_POLY_RECYCLE','EQ_MSEC_RECYCLE'):
            s=selections.get(kind)
            if s: chosen.append((kind,selected_m if kind=='EQ_MSEC_RECYCLE' else 0,s['selected']))
        for kind,m,k in chosen:
            key=strategy_key(kind,m,k)
            screening=next((s for s in screens if s['strategy']==key and s['status']!='completed'),None)
            if screening and screening['status']=='COMPUTATIONALLY_DOMINATED_SCREENING': continue
            if screening and screening['status']=='PRECONDITIONER_NUMERICAL_STABILITY_FAILURE': continue
            for n in NETWORKS:
                result=pool.request(n,kind,m,k,[e for e in edges if e['network']==n])
                if result['status']=='PRECONDITIONER_NUMERICAL_STABILITY_FAILURE': break
        pool.close();pool=WorkerPool()
        write_results(config,screens,selections,None if history_ok else 'MULTISECANT_HISTORY_NOT_QUALIFIED')
        verify(config)
        decision=json.loads((root/'decision.json').read_text())
        complete(config,decision['primary_status'])
        print('36EC-C completed: '+decision['primary_status'],flush=True)
    except (KeyboardInterrupt,StopRequested):
        atomic_json(dict(reason='User stop; resume validates exact configuration',requested_unix_seconds=time.time()),root/'STOP_REQUESTED.json')
        print('36EC-C stopping at saved restart/RHS boundaries; rerun the same command to resume.',flush=True)
    finally:
        pool.close()
        if lock.exists(): lock.unlink()


def prepare_child(n):
    config=load_config();digest=configuration_digest(config)
    prior=checkpoint_load(OUTPUT/f'checkpoints/preparation_prior_{n}.pkl',digest)
    try: result=extend_history_preparation(n,config,digest,prior) if prior else prepare_network(n,config,digest)
    except StopRequested: return
    checkpoint_save(result,OUTPUT/f'checkpoints/prepared_{n}.pkl',digest)
