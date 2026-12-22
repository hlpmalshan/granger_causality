"""Bounded optimization pilot; no complete 38A production ablation is launched."""
import copy
import json
from pathlib import Path
import numpy as np
from src.stats.opt38_support import (STAGES,ALPHA_THRESHOLDS,identify_hard_case,hard_model,parent_unit,parent_fit,
    parent_configuration,same_scientific_state,noninterference)
from src.utils.opt38_environment import PARENT_ROOT
from src.utils.opt38_io import artifact
from src.utils.gp_nonvar_io import atomic_json,atomic_csv
from src.stats.opt38_jobs import run_job,threshold_key
from src.stats.opt38_metrics import evaluate,compare,alpha_diagnostic
from src.utils.opt38_monitor import OptimizationMonitor
from src.utils.edge_uq_experiment_support import configuration_digest
from src.ssm.hybrid_gp_refit import array_hash

TABLES=('reference_continuation','reference_threshold_snapshots','alpha_convergence_diagnostics','alpha_offending_groups',
    'stopping_rule_audit','inner_cm_comparison','warm_start_comparison','io_overhead_comparison',
    'squarem_comparison','optimization_validation')


def efficient(cost,baseline):
    calls=float(baseline.get('kalman_calls',0))/max(float(cost.get('kalman_calls',0)),1.)
    wall=float(baseline.get('numerical_fit_wall_seconds',0))/max(float(cost.get('numerical_fit_wall_seconds',0)),1e-12)
    return dict(smoother_call_reduction=calls,numerical_wall_speedup=wall,efficiency_target_met=bool(calls>=2 or wall>=1.5))


class Pilot:
    def __init__(self,root,cache,config,digest,progress):
        self.root,self.cache,self.config,self.digest,self.progress=Path(root),Path(cache),config,digest,progress
        self.jobs={}
        self.tables={k:[] for k in TABLES}
        self.rank_rows=[]
        self.status='38A_OPT_INCOMPLETE'
        self.reason=None
        self.stage='identify'
        self.flags={}
        self.selected=None

    def save(self):
        atomic_json(dict(primary_status=self.status,stage=self.stage,reason=self.reason,configuration_digest=self.digest,
            completed_jobs=list(self.jobs),full_38A_ablation_started=False),self.root/'progress_status.json')
        for name,rows in self.tables.items():
            atomic_csv(rows or [dict(execution_status='NOT_RUN',reason=self.reason or 'Stage not reached')],self.root/(name+'.csv'))
        atomic_csv(self.rank_rows or [dict(execution_status='NOT_RUN')],self.root/STAGES[2]/'alpha_rank_stability.csv')

    def job(self,name,spec):
        self.progress.set(name,len(self.jobs))
        self.save()
        result=run_job(self.root,self.cache,self.digest,self.config,name,spec,self.progress)
        self.jobs[name]=result
        self.save()
        return result

    def spec(self,method=None,cell=None,support_name=None,**options):
        base=dict(data_name=self.hard['data_name'],method=method or self.hard['meta']['method'],
            cell=cell or self.hard['meta']['cell'],support_name=support_name if support_name is not None else self.hard['support_name'],
            optimizer='optimized',inner=1,tau_alpha=getattr(self,'tau',1e-4),budget=1200,checkpoint_interval=10)
        base.update(options)
        if base['method']=='IND-DENSE':
            base['support_name']=None
        return base

    def evaluation(self,result,method=None):
        model=result['model']
        method=method or result.get('spec',{}).get('method',self.hard['meta']['method'])
        key=configuration_digest(dict(method=method,converged=bool(model.converged_),objective=float(model.history_[-1]['ELBO']),
            likelihood=float(model.history_[-1]['observed_log_likelihood']),
            arrays={k:array_hash(np.asarray(v)) for k,v in dict(A=model.A_mean_matrices_,
                B=model.B_matrices,Q=model.Q,alpha=model.alpha_mean_,state=model.smoothed_state_mean_).items()}))
        def calculate():
            point=copy.deepcopy(model)
            monitor=OptimizationMonitor(self.cache/'disabled',enabled=False)
            point.attach_monitor(monitor,'EVALUATION')
            return evaluate(point,self.data,self.truth,self.config,self.rule,self.config['scientific_configuration']['screen_SHA256'],method)
        return artifact(self.root,self.digest,'EVAL_'+key,calculate)

    def compared(self,result,reference,method=None):
        method=method or result.get('spec',{}).get('method',self.hard['meta']['method'])
        point=self.evaluation(result,method)
        reference_point=self.evaluation(reference,method)
        model=result['model']
        values,ranks=compare(point,reference_point,self.data,model.estimate_B_,model.estimate_Q_,method)
        return values,ranks

    def identify(self):
        self.stage='stage_0_reconstruct_failure'
        self.hard=identify_hard_case()
        self.data=parent_unit(self.hard['data_name'])['data']
        from src.stats.bq38_support import load_historical_data
        historical=load_historical_data(self.hard['meta']['network'],self.hard['meta']['replicate'])['data']
        for key in ('A','B','Q','C','R','u','x','y','mask'):
            if not np.array_equal(self.data[key],historical[key]):
                raise ValueError('38A observation differs from frozen 37G input: '+key)
        self.hard['verified_data_array_SHA256']={key:array_hash(np.asarray(self.data[key]))
            for key in ('A','B','Q','C','R','u','x','y','mask')}
        self.truth=parent_unit('truth_gc_'+str(self.hard['meta']['network']))
        self.rule=json.loads((PARENT_ROOT/'frozen_screen_rule.json').read_text())
        model=hard_model(self.hard)
        for value in (model.A_mean_matrices_,model.B_matrices,model.Q,model.smoothed_state_mean_):
            if not np.all(np.isfinite(value)):
                raise ValueError('HARD_CASE checkpoint contains nonfinite scientific state')
        from src.utils.gp_nonvar_io import checkpoint_load
        pointer=json.loads(Path(self.hard['checkpoint']).read_text())
        previous=checkpoint_load(Path(self.hard['checkpoint']).parent/pointer['previous_state_file'],
            configuration_digest(parent_configuration()))
        finite=np.isfinite(model.alpha_mean_)&np.isfinite(previous.alpha_mean_)
        delta=float(np.linalg.norm(model.alpha_mean_[finite]-previous.alpha_mean_[finite])/
            max(np.linalg.norm(previous.alpha_mean_[finite]),1e-12))
        if delta!=model.history_[-1]['alpha_relative_change']:
            raise ValueError('The previous alpha state does not reproduce the saved convergence statistic')
        summary,group=alpha_diagnostic(model,previous.alpha_mean_,self.data['mask'],1200)
        self.tables['alpha_convergence_diagnostics'].append(dict(optimizer='HISTORICAL_HARD_CASE',**summary))
        self.tables['alpha_offending_groups'].append(dict(optimizer='HISTORICAL_HARD_CASE',**group))
        self.hard.update(alpha_tail_diagnostics=summary,offending_group_diagnostic=group)
        self.hard.update(checkpoint_integrity_passed=True,common_start_reconstruction_required=True,
            common_start_original_states_available=[1199,1200])
        atomic_json(self.hard,self.root/'hard_case_identification.json')
        atomic_json(self.hard,self.root/STAGES[0]/'hard_case.json')
        self.save()

    def reconstruct(self):
        self.common=self.job('COMMON_START_RECONSTRUCT_200',self.spec(optimizer='original',target_iteration=200,checkpoint_interval=10))
        if self.common['model'].n_iter_!=200:
            raise ValueError('Reconstruction did not reach the required common start')
        atomic_json(dict(iteration=200,artifact='COMMON_START_RECONSTRUCT_200',
            trajectory_verification='pending exact replay to saved iteration 1200'),self.root/STAGES[0]/'common_start.json')

    def reference(self):
        self.stage='stage_1_reference_continuation'
        self.reference_result=self.job('REFERENCE_CONTINUATION',self.spec(optimizer='original',hard_case=self.hard,
            target_iteration=1700,checkpoint_interval=1,save_milestones=[1400]))
        model=self.reference_result['model']
        self.flags['reference_status']='REFERENCE_CONVERGED' if model.converged_ else 'REFERENCE_NOT_FULLY_CONVERGED'
        self.tables['reference_continuation']=model._opt38_state['trace']
        self.collect_diagnostics('REFERENCE_CONTINUATION',self.reference_result)
        self.save()

    def collect_diagnostics(self,name,result):
        state=result['model']._opt38_state
        self.tables['alpha_convergence_diagnostics'].extend(dict(optimizer=name,**r) for r in state['alpha_diagnostics'])
        self.tables['alpha_offending_groups'].extend(dict(optimizer=name,**r) for r in state['offending_groups'])
        self.tables['io_overhead_comparison'].append(dict(optimizer=name,**result['cost']))

    def stopping_audit(self):
        self.stage='stage_2_stopping_rule_audit'
        replay=self.job('REPLAY_200_TO_1200',self.spec(optimizer='original',start_artifact='COMMON_START_RECONSTRUCT_200',
            target_iteration=1200,checkpoint_interval=1))
        exact=same_scientific_state(replay['model'],hard_model(self.hard))
        atomic_json(dict(passed=all(exact.values()),comparisons=exact,numerical_arrays_bitwise_identical=all(exact.values())),
            self.root/STAGES[0]/'trajectory_equivalence.json')
        if not all(exact.values()):
            raise ValueError('Reconstructed original trajectory differs from the historical checkpoint; comparisons stopped')
        atomic_json(dict(iteration=200,artifact='COMMON_START_RECONSTRUCT_200',trajectory_verification='bitwise passed at iteration 1200'),
            self.root/STAGES[0]/'common_start.json')
        self.collect_diagnostics('REPLAY_200_TO_1200',replay)
        reference=self.reference_result
        # The original continuation is performed only once. Join its measured
        # costs to the exactly matching replay prefix to form INNER1.
        baseline_model=reference['model']
        if baseline_model.n_iter_>1400:
            baseline_model=artifact(self.root,self.digest,'REFERENCE_CONTINUATION_iteration_1400')['model']
        trace=[*replay['model']._opt38_state['trace'],*baseline_model._opt38_state['trace']]
        costs={}
        for key in ('outer_iterations','kalman_calls','rts_calls','posterior_moment_computations',
            'total_inner_CM_cycles','numerical_fit_wall_seconds','numerical_CPU_seconds','checkpoint_seconds',
            'telemetry_seconds','number_checkpoint_writes','number_monitor_writes','actual_process_wall_seconds'):
            costs[key]=replay['cost'].get(key,0)+reference['cost'].get(key,0)
        if reference['model'].n_iter_>1400:
            tail=baseline_model._opt38_state['trace'][-1]
            costs.update(outer_iterations=1200,kalman_calls=replay['cost']['kalman_calls']+tail['kalman_calls'],
                rts_calls=replay['cost']['kalman_calls']+tail['kalman_calls'],
                posterior_moment_computations=replay['cost']['kalman_calls']+tail['kalman_calls'],total_inner_CM_cycles=1200,
                numerical_fit_wall_seconds=replay['cost']['numerical_fit_wall_seconds']+tail['cumulative_wall_seconds'],
                numerical_CPU_seconds=replay['cost']['numerical_CPU_seconds']+tail['cumulative_CPU_seconds'],
                actual_process_wall_seconds=float('nan'),actual_wall_for_partial_reference_not_available=True)
        self.baseline=dict(model=baseline_model,cost=costs,spec=self.spec(optimizer='original'))
        self.baseline_trace=trace
        self.flags['baseline_cost_scope']='COMMON_START iteration 200 through original stop, joined across a bitwise-verified iteration-1200 boundary'
        snapshots=[*replay['model']._opt38_state['snapshots'],*reference['model']._opt38_state['snapshots']]
        audited={}
        for tau in ALPHA_THRESHOLDS:
            options=sorted([s for s in snapshots if s['rule']=='composite' and s['alpha_tolerance']==tau and s['iteration']<=1400],key=lambda s:s['iteration'])
            if not options:
                self.tables['stopping_rule_audit'].append(dict(alpha_tolerance=tau,scientifically_equivalent=False,reason='No composite crossing'))
                continue
            snapshot=options[0]
            result=artifact(self.root,self.digest,snapshot['snapshot'])
            result['spec']=self.spec()
            # A continuation snapshot stores tail timing; add the verified
            # replay prefix for fair costs from COMMON_START.
            state=result['model']._opt38_state
            rows=state['trace']
            latest=rows[-1] if rows else dict(kalman_calls=0,cumulative_wall_seconds=0)
            from_tail=state['origin_iteration']==1200
            result['cost']=dict(outer_iterations=snapshot['iteration']-200,
                converged=True,
                kalman_calls=latest['kalman_calls']+(replay['cost']['kalman_calls'] if from_tail else 0),
                numerical_fit_wall_seconds=latest['cumulative_wall_seconds']+(replay['cost']['numerical_fit_wall_seconds'] if from_tail else 0))
            comparison,ranks=self.compared(result,reference)
            row=dict(alpha_tolerance=tau,snapshot=snapshot['snapshot'],iteration=snapshot['iteration'],**comparison,
                **efficient(result['cost'],self.baseline['cost']))
            self.tables['stopping_rule_audit'].append(row)
            self.rank_rows.extend(dict(optimizer='stopping_audit',alpha_tolerance=tau,iteration=snapshot['iteration'],**r) for r in ranks)
            audited[tau]=result
        safe=[r for r in self.tables['stopping_rule_audit'] if r.get('scientifically_equivalent')]
        self.tau=max((r['alpha_tolerance'] for r in safe),default=1e-4)
        self.flags['selected_alpha_tolerance']=self.tau
        self.stopping_result=audited.get(self.tau)
        for snapshot in snapshots:
            if snapshot['rule']!='alpha':
                continue
            result=artifact(self.root,self.digest,snapshot['snapshot'])
            point=self.evaluation(result)
            comparison,_=self.compared(result,reference)
            self.tables['reference_threshold_snapshots'].append({**snapshot,**point['metrics'],**comparison})
        self.save()

    def inner_cm(self):
        self.stage='stage_3_inner_cm'
        baseline_comparison,_=self.compared(self.baseline,self.reference_result)
        self.tables['inner_cm_comparison'].append(dict(optimizer='INNER1_ORIGINAL',**self.baseline['cost'],**baseline_comparison))
        candidates=[]
        if self.stopping_result is not None:
            point=self.stopping_result
            comparison,_=self.compared(point,self.reference_result)
            point['model'].converged_=True
            row=dict(optimizer='COMPOSITE_INNER1',inner=1,**point['cost'],**comparison,**efficient(point['cost'],self.baseline['cost']))
            self.tables['inner_cm_comparison'].append(row)
            if comparison['scientifically_equivalent']:
                candidates.append((row,point))
        for inner in (5,10):
            name=f'INNER{inner}'
            point=self.job(name,self.spec(start_artifact='COMMON_START_RECONSTRUCT_200',inner=inner))
            comparison,_=self.compared(point,self.reference_result)
            row=dict(optimizer=name,inner=inner,**point['cost'],**comparison,**efficient(point['cost'],self.baseline['cost']))
            self.tables['inner_cm_comparison'].append(row)
            self.collect_diagnostics(name,point)
            if comparison['scientifically_equivalent'] and point['model'].converged_:
                candidates.append((row,point))
        if not candidates:
            self.flags['no_validated_inner_candidate']=True
            self.best_row=dict(inner=1,optimizer='INNER1_ORIGINAL',**self.baseline['cost'],efficiency_target_met=False)
            self.best_result=self.baseline
        else:
            # Prefer the simplest candidate that already meets the target.
            useful=[pair for pair in candidates if pair[0]['efficiency_target_met']]
            self.best_row,self.best_result=min(useful or candidates,key=lambda p:(p[0]['inner'],p[0]['numerical_fit_wall_seconds'])
                if useful else (p[0]['numerical_fit_wall_seconds'],p[0]['inner']))
        self.selected=dict(inner=self.best_row['inner'],tau_alpha=self.tau,squarem=False,warm_starts=False)
        self.save()

    def warm_starts(self):
        self.stage='stage_4_warm_start_io'
        self.warm_results={}
        for code,cell in (('C10','BEST_QKNOWN'),('C01','BKNOWN_QEST')):
            prefix=f'primary_{code}_370106_0'
            hard_name=f'WARM_{code}_HARD'
            hard=self.job(hard_name,self.spec(method='IND-HARD-REFIT',cell=cell,support_name=prefix+'_support',
                warm_parent=prefix+'_IND-DENSE_fit',inner=self.selected['inner']))
            original=parent_fit(prefix+'_IND-HARD-REFIT_fit')
            comparison,_=self.compared(hard,original,'IND-HARD-REFIT')
            self.tables['warm_start_comparison'].append(dict(cell=cell,method='IND-HARD-REFIT',**hard['cost'],**comparison))
            self.collect_diagnostics(hard_name,hard)
            if not comparison['scientifically_equivalent'] or not hard['model'].converged_:
                self.tables['warm_start_comparison'].append(dict(cell=cell,method='G2_TDC_025',
                    status='NOT_RUN_UPSTREAM_WARM_HARD_FAILED',scientifically_equivalent=False,converged=False))
                continue
            # G2 receives all four blocks from this completed, validated HARD
            # warm fit; use a committed model artifact as its initializer.
            name=f'WARM_{code}_G2'
            point=self.job(name,self.spec(cell=cell,support_name=prefix+'_support',warm_artifact=hard_name,
                inner=self.selected['inner']))
            reference=self.reference_result if code=='C01' else parent_fit(prefix+'_G2_TDC_025_fit')
            comparison,_=self.compared(point,reference)
            row=dict(cell=cell,method='G2_TDC_025',**point['cost'],**comparison,
                upstream_warm_HARD_equivalent=bool(self.tables['warm_start_comparison'][-1]['scientifically_equivalent']))
            self.tables['warm_start_comparison'].append(row)
            self.warm_results[code]=point
            self.collect_diagnostics(name,point)
        self.flags['warm_starts_validated']=bool(all(r['scientifically_equivalent'] and r.get('converged',False)
            for r in self.tables['warm_start_comparison']))
        if self.flags['warm_starts_validated'] and not self.best_row.get('efficiency_target_met',False):
            combined_cost={key:self.jobs['WARM_C01_HARD']['cost'].get(key,0)+self.warm_results['C01']['cost'].get(key,0)
                for key in ('kalman_calls','numerical_fit_wall_seconds')}
            ratio=efficient(combined_cost,self.baseline['cost'])
            self.flags['warm_pipeline_efficiency']=ratio
            if ratio['efficiency_target_met']:
                self.selected['warm_starts']=True
                self.best_result=self.warm_results['C01']
                self.best_row.update(ratio,optimizer='WARM_START_PIPELINE')
        self.save()

    def squarem(self):
        self.stage='stage_5_squarem'
        model=self.best_result['model']
        last=model.history_[-1]
        alpha_only=(last['A_relative_change']<1e-4 and last.get('B_relative_change',0)<1e-4 and
            last.get('Q_relative_change',0)<1e-4 and last['observed_log_likelihood_relative_change']<1e-6 and
            last['alpha_relative_change']>=self.tau)
        needed=(self.best_result['cost'].get('kalman_calls',0)>400 or
            self.best_row.get('numerical_wall_speedup',0)<1.5 or alpha_only)
        self.flags['squarem_activation']=dict(activated=bool(needed),alpha_only_limiter=bool(alpha_only))
        if not needed:
            self.tables['squarem_comparison']=[dict(status='SQUAREM_NOT_NEEDED')]
            self.progress.total=max(len(self.jobs),12)
            self.save()
            return
        point=self.job('SQUAREM',self.spec(start_artifact='COMMON_START_RECONSTRUCT_200',inner=self.selected['inner'],squarem=True))
        comparison,_=self.compared(point,self.reference_result)
        row=dict(optimizer='SQUAREM',**point['cost'],**comparison,**efficient(point['cost'],self.baseline['cost']))
        self.tables['squarem_comparison']=[row]
        self.collect_diagnostics('SQUAREM',point)
        if row['scientifically_equivalent'] and point['model'].converged_ and row['efficiency_target_met'] and not self.best_row.get('efficiency_target_met'):
            self.selected.update(squarem=True,warm_starts=False)
            self.best_result,self.best_row=point,row
        self.save()

    def validation(self):
        self.stage='stage_6_validation'
        candidates=[('A_HARD_CASE',self.best_result,self.reference_result,self.hard['meta']['method'])]
        # Case B reuses the completed estimated-B reference. Case C is a dense
        # estimated-Q case and therefore also audits support/rank stability.
        for label,code,cell,method in (('B_ESTIMATED_B','C10','BEST_QKNOWN','G2_TDC_025'),
            ('C_ESTIMATED_Q_DENSE','C01','BKNOWN_QEST','IND-DENSE')):
            prefix=f'primary_{code}_370106_0'
            if self.selected['warm_starts'] and code=='C10':
                point=self.warm_results['C10']
            else:
                point=self.job('OPT38A_'+label,self.spec(method=method,cell=cell,support_name=prefix+'_support',
                    inner=self.selected['inner'],squarem=self.selected['squarem']))
            reference=parent_fit(prefix+'_'+method+'_fit')
            candidates.append((label,point,reference,method))
            if method=='IND-DENSE':
                patience=self.job('RANK_PATIENCE_20',self.spec(method=method,cell=cell,
                    inner=self.selected['inner'],squarem=self.selected['squarem'],patience=True))
                audit,ranks=self.compared(patience,reference,method)
                atomic_csv([dict(candidate='ALPHA_RANK_PATIENCE_20',**patience['cost'],**audit)],
                    self.root/STAGES[6]/'rank_patience_comparison.csv')
                self.rank_rows.extend(dict(optimizer='ALPHA_RANK_PATIENCE_20',**r) for r in ranks)
                self.flags['rank_patience_diagnostic_safe']=bool(audit['scientifically_equivalent'] and patience['model'].converged_)
        for label,point,reference,method in candidates:
            comparison,ranks=self.compared(point,reference,method)
            self.tables['optimization_validation'].append(dict(case=label,method=method,**point['cost'],**comparison,
                final_radius=self.evaluation(point,method)['metrics']['spectral_radius']))
            self.rank_rows.extend(dict(optimizer=label,**r) for r in ranks)
        valid=all(row['scientifically_equivalent'] and row.get('converged',False) and row['final_radius']<1
            for row in self.tables['optimization_validation'])
        valid=valid and bool(self.best_row.get('efficiency_target_met',False))
        self.flags['all_three_cases_equivalent_converged_stable']=bool(valid)
        if valid:
            if self.selected['squarem']:
                self.status='38A_SQUAREM_ACCELERATION_VALIDATED'
            elif self.selected['warm_starts']:
                self.status='38A_CONVERGENCE_OPTIMIZATION_VALIDATED'
            elif self.selected['inner']>1:
                self.status='38A_INNER_CM_ACCELERATION_VALIDATED'
            else:
                self.status='38A_RELAXED_ALPHA_STOPPING_VALIDATED'
        else:
            self.status='38A_NO_SAFE_CONVERGENCE_ACCELERATION_FOUND'
        self.progress.total=len(self.jobs)
        self.save()

    def run(self,through=6,identify_only=False):
        self.identify()
        if identify_only:
            self.status='38A_OPT_INPUTS_VERIFIED'
            return
        self.reconstruct()
        if through==0:
            return
        self.reference()
        if through==1:
            return
        self.stopping_audit()
        if through==2:
            return
        self.inner_cm()
        if through==3:
            return
        self.warm_starts()
        if through==4:
            return
        self.squarem()
        if through==5:
            return
        self.validation()
