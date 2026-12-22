"""Run the checkpointed 41W moment fusion and gated feedback experiment."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path
import sys
from time import monotonic, perf_counter
from traceback import format_exc

import pandas as pd
import psutil

from experiments.experiment_41w import reporting, study
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit

ROOT=Path('results/experiment_41w_moment_fusion_feedback')
STAGES=('validation','fusion','conditional-noise','posterior-response','feedback','confirmation')
FILES=dict(moment='moment_fusion_results',psd='psd_diagnostics',weights='fusion_weight_diagnostics',
           temporal='temporal_pooling_results',score='score_fidelity',information='information_fidelity',
           edge='edgewise_amplitude_corrections',support='support_conditioned_recovery',recovery='practical_recovery',
           frequency='frequency_resolved_gc_errors',runtime='runtime_breakdown')
KEY=study.u.KEY
r,qrun,v=study.r,study.qrun,study.v


def setup(root):
    config,cohort=v.setup(root)
    status=json.loads((v.ROOT/'terminal_status.json').read_text())
    _,ref=v.historical(v.ROOT)
    if status['status']!='COMPLETED' or status['digest']!=ref:
        raise ValueError('A completed matching 41V archive is required')
    if v.ROOT.resolve() in (root.resolve(),*root.resolve().parents):
        raise ValueError('Choose an isolated 41W results folder')
    dependencies=[v.ROOT/'experiment_config.json',v.ROOT/'terminal_status.json',v.ROOT/'historical_noninterference.json',
                  *sorted((v.ROOT/'artifacts').glob('*.sha256.json'))]
    code=[*Path('experiments/experiment_41w').glob('*.py'),Path('src/stats/moment_fusion41w.py')]
    return dict(config,ref_v=ref,history_41w={str(p):r.s.g.A.file_hash(p) for p in dependencies},
                code_41w={str(p):r.s.g.A.file_hash(p) for p in code},draws_41w=32,grid_41w=list(study.GRID),
                gates_41w=dict(MSE_reduction=.10,inactive_tolerance=.05,coverage=80,response_gamma=.50,
                               iterations=3,update_tolerance=1e-6,cumulative_lower=.25,cumulative_upper=3.)),cohort


def task(root,digest,config,meta,entry,phase,nomination):
    token=qrun.token(meta)
    c=v.context(root,digest,config,meta,entry)
    key=token+'_A'
    archive=unit(root,digest,key,lambda:study.prepare(root,digest,c,config))
    valid=unit(root,digest,token+'_A_reproduction',lambda:study.reproduce(c,config,archive))
    if phase=='validation':
        return dict(checks=archive['checks'],reproduction=valid,
                    usage=dict(gls_seconds=archive['gls_seconds'],posterior_seconds=archive['posterior_seconds']))
    began=perf_counter()
    memory=unit(root,digest,token+'_temporal',lambda:study.history(config,c,archive))
    pool_seconds=perf_counter()-began
    if phase=='conditional-noise':
        return unit(root,digest,token+'_E',lambda:study.conditional(root,digest,c,config,archive,memory,config['draws_41w']))
    nominal=unit(root,digest,token+'_BCD',lambda:study.nominal(root,digest,c,config,archive,memory))
    if phase=='fusion':
        return dict(rows=nominal['rows'],change=memory['rows'],seconds=pool_seconds)
    if phase=='posterior-response':
        return unit(root,digest,token+'_'+nomination+'_F',lambda:study.response(
            root,digest,c,config,archive,nomination,nominal['saved']))
    if phase=='feedback':
        return unit(root,digest,token+'_'+nomination+'_G',lambda:study.refinement(
            root,digest,c,config,archive,memory,nomination,nominal['saved']))
    raise ValueError(phase)


def panel(root,digest,config,cohort,phase,workers,nomination=None):
    from experiments.experiment_41w.__main__ import task as worker

    workers=min(workers,len(cohort))
    results={}
    manifest=[]
    tty=sys.stderr.isatty()
    start=monotonic()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        pending={executor.submit(worker,root,digest,config,m,e,phase,nomination):qrun.token(m) for m,e in cohort}
        try:
            while pending:
                done,_=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
                for future in done:
                    key=pending.pop(future)
                    try:
                        results[key]=future.result()
                        manifest.append(dict(task=key,status='COMPLETED'))
                    except Exception:
                        manifest.append(dict(task=key,status='FAILED',traceback=format_exc()))
                        atomic_csv(manifest,root/phase/'run_manifest.csv')
                        raise
                if done:
                    atomic_csv(manifest,root/phase/'run_manifest.csv')
                if tty or done:
                    completed=len(results)
                    filled=20*completed//len(cohort)
                    elapsed=monotonic()-start
                    eta=f'{elapsed*(len(cohort)-completed)/completed/60:.1f} min' if completed else 'pending'
                    line=(f'41W {phase} [{"#"*filled}{"-"*(20-filled)}] {completed}/{len(cohort)} '
                          f'| workers {min(workers,len(pending))}/{workers} | ETA {eta}')
                    if phase=='conditional-noise':
                        saved=sum(1 for _ in (root/'artifacts').glob('*_DRAW*.pkl'))
                        line+=f' | draws {saved}/{len(cohort)*config["draws_41w"]}'
                    print(('\r' if tty else '')+line.ljust(120),end='' if tty else '\n',file=sys.stderr,flush=True)
        except BaseException:
            for future in pending:
                future.cancel()
            raise
    if tty:
        print(file=sys.stderr)
    return [results[qrun.token(m)] for m,_ in cohort]


def documents(root):
    qrun.save_text(root/'README.md',"""# Experiment 41W

Run `python -u -m experiments.experiment_41w --through-stage conditional-noise --workers 3 --resume`.
Stages also include validation, fusion, posterior-response, feedback and confirmation.
The default stops after matched conditional noise. Posterior response and feedback open only at their gates.
`terminal_status.json` records execution status. `decision_summary.json` records each scientific gate and deferral.
""")
    qrun.save_text(root/'historical_method_audit.md',"""# Historical method audit

- 38I–38J implemented GLS observation-noise correction and tested PSD stabilization. 38K–38P separated M-step pressure and posterior geometry from recurrent parameter feedback.
- 40F–40H used conditional nuisance refits and recurrent optimization trajectories with step controls. 41A–41C studied sparse support and restricted coefficient refinements.
- 41O–41P accumulated structural evidence across time. 41W accumulates quantitative joint lag-response scatter without changing support or refitting archived VB models.
- 41Q decomposed coefficient magnitude and lag direction error. 41R provides GLS projection, bounded ray solves and spectral GC evaluation. 41S supplies exact FWL temporal noise correction and SELF nuisance profiling. 41T supplies stability backtracking and matched protected-ray policies.
- 41U supplies exact posterior contraction and matched conditional noise draws. 41V supplies frozen-uncertainty generating-model interventions and the innovations likelihood.
- Abeysekara, Simon and Babadi use a dynamic precision model with Wishart scatter observations and a product-Wishart smoothing approximation. 41W borrows shrinkage and forgetting ideas for coefficient-estimation scatter. Adjacent augmented lag rows share samples, so the Wishart observation model is not applied to these rows. [Paper](https://cansl.isr.umd.edu/simonlab/pubs/AbeysekaraEtAlACSSC2024.pdf#page=2)
""")
    qrun.save_text(root/'methodology.md',"""# 41W methods and fixed gates

Joint 120-dimensional scatters use 995 transitions and lag ordering 1–5 then response. The full exact observation-noise correction is the Kronecker product of the shifted temporal projection traces and the projected GLS covariance. This corrects fixed-design scatter in expectation. Nonlinear coefficient corrections have no corresponding unbiasedness guarantee. The posterior scatter includes local second moments minus the exact global projection covariance contraction.

The raw grid mixes entire scatters before nuisance profiling. The cap uses the greatest feasible weight by bisection with relative PSD tolerance 1e-10. JOINT-PSD is the nearest joint PSD matrix under the Frobenius norm. SHRINK adds an equal Frobenius penalty toward the posterior before PSD projection, halving the observation weight before projection. Both report actual matrix perturbation. The archived GLS endpoint retains its R sensitivity guard. All other grid and policy candidates use the inherited fixed-ray geometric and stability guards.

Temporal estimates use consecutive, nonoverlapping 1000-sample windows with the same within-window FWL recipe and no future data. Each block contributes its scatter and 995 transitions. Dividing by weighted transitions and multiplying by 995 restores target units. Effective transitions are the weight-based Kish count, descriptive under temporal dependence. EWMA uses powers of the registered rates. STATIC resets at the most recent observed covariance alarm. CHANGE-AWARE discounts at 0.80 and multiplies past mass by the squared ratio of the causal compatibility threshold to any exceeding contrast. The threshold is the larger of 0.20 and twice the median of prior contrasts.

Reliability estimates paired block fluctuations from ten contiguous blocks in common posterior SELF-orthogonal coordinates. The observation weight minimizes variance of a same-recording mixture using paired covariance, then clips to [0,1]. This targets variability and does not identify bias. Agreement discounts both angular and magnitude disagreement. Temporal reliability discounts the weight at observed changes and uses the change-aware scatter. Projected reliability weights coordinates by posterior information and attenuates disagreement. Fixed policy uses 0.20. All five policies are globally weighted and capped for PSD. Oracle grid optima are reported separately. The candidate order is fixed as the order in the CLI implementation before outcomes.

Conditional qualification requires 32 matched draws across both registered targets in each rho, 10% lower accepted correction MSE than POST and improvement over GLS, no aggregate true-amplitude degradation, at most 5% worsening in inactive coefficient and GC errors, archived coverage of at least 80 of 120 directions per condition, corresponding mean conditional coverage, stable dynamics, and an archived score or protected-amplitude improvement. FIT feedback is gated in both conditions by better fixed-anchor score and correction fidelity at gamma 0.50, with score improvement over the matched posterior generating-model comparator.

Iterative refinement retains the original protected rays and fixed nuisance parameters, re-centers at each accepted A and reuses the same observation evidence. It allows three accepted steps, direction-specific amplitude bounds, a cumulative amplitude interval of 0.25 to 3 times starting magnitude, observed likelihood consistency, no more than 5% increase in observation score norm, stability, oscillation detection and last-accepted retention. Frozen variational coefficient uncertainty is held throughout. No independently trained holdout models are available for claiming held-out predictive evidence.
""")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',choices=STAGES,default='conditional-noise')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--results-dir',type=Path,default=ROOT)
    args=parser.parse_args()
    if args.workers<1:
        parser.error('Use at least one worker')
    root=r.s.g.A.native(args.results_dir)
    config,cohort=setup(root)
    digest=r.s.g.A.configuration_digest(config)
    root.mkdir(parents=True,exist_ok=True)
    workers=min(args.workers,3,psutil.cpu_count(logical=False) or 1,
                max(1,int((psutil.virtual_memory().available/2**30-1.5)//1.8)))
    with exclusive_run(root/'_RUNNING.lock'):
        path=root/'experiment_config.json'
        if path.exists() and (not args.resume or json.loads(path.read_text())!=config):
            parser.error('Existing artifacts require --resume with the same 41W configuration')
        requested=args.through_stage
        status_path=root/'terminal_status.json'
        if args.resume and status_path.exists():
            previous=json.loads(status_path.read_text())
            if previous.get('status')=='COMPLETED':
                requested=max(requested,previous['requested_stage'],key=STAGES.index)
        desired=STAGES.index(requested)
        atomic_json(config,path)
        documents(root)
        stages={letter:'NOT_REQUESTED' for letter in 'ABCDEFGH'}
        decision=dict(stages=stages,classification='VALIDATED_REPRODUCTION',feasibility=[],response_gate=[],
                      practical=[],independent_confirmation='NOT_REQUESTED')
        resource=dict(workers=workers)
        tables={}
        bias,conditional_gc,response,feedback=pd.DataFrame(),pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
        phase='validation'
        def status(state,**extra):
            atomic_json(dict(status=state,stage=phase,digest=digest,**extra),root/'terminal_status.json')
        try:
            status('RUNNING')
            checks=study.validate()
            reproduction=panel(root,digest,config,cohort,phase,workers)
            atomic_csv([*checks,*(dict(m,**row) for (m,_),rec in zip(cohort,reproduction) for row in rec['checks'])],
                       root/'observation_moment_validation.csv')
            atomic_csv([dict(m,**row) for (m,_),rec in zip(cohort,reproduction) for row in rec['reproduction']],
                       root/'posterior_reproduction.csv')
            prep=[dict(m,method='MOMENT-PREPARATION',**rec['usage']) for (m,_),rec in zip(cohort,reproduction)]
            stages['A']='COMPLETED'
            if desired>=1:
                phase='fusion'
                status('RUNNING')
                nominal=panel(root,digest,config,cohort,phase,workers)
                stages.update(B='COMPLETED',C='COMPLETED',D='COMPLETED')
                tables={key:pd.DataFrame([row for record in nominal for row in record['rows'][key]]) for key in FILES}
                change=pd.DataFrame([row for rec in nominal for row in rec['change']])
                # Change labels are appended only after every causal weighting decision is cached.
                from experiments.experiment_41o.structure import archive_unit
                truth=[]
                for m,_ in cohort:
                    label=r.s.g.label(qrun.item_for(m))+'_'+m['scenario']
                    segment=archive_unit(config,label+'_STREAM')['blend']
                    truth.extend(dict(m,history_end=stop,true_change_fraction=segment[stop-1])
                                 for stop in range(1000,m['window_end']+1,1000))
                change=change.merge(pd.DataFrame(truth),on=[*KEY,'history_end'],validate='one_to_one')
                atomic_csv(change,root/'temporal_change_tracking.csv')
                for key,filename in FILES.items():
                    atomic_csv(tables[key],root/(filename+'.csv'))
                resource['nominal_method_seconds']=float(tables['recovery'].seconds.median())
                resource['conditional_rough_seconds']=float(4*32*(50*resource['nominal_method_seconds'])/workers)
                resource['response_rough_seconds']=float(12*13*pd.DataFrame(prep).posterior_seconds.median()/workers)
                resource['feedback_rough_seconds']=float(12*11*pd.DataFrame(prep).posterior_seconds.median()/workers)
                atomic_json(resource,root/'computational_resource_plan.json')
                runtime=[*prep,*tables['runtime'].to_dict('records')]
                atomic_csv(runtime,root/'runtime_breakdown.csv')
                decision['classification']='FUSION_DIAGNOSTICS_ONLY'
                qualified=[]
                if desired>=2:
                    phase='conditional-noise'
                    status('RUNNING')
                    subset=[(m,e) for m,e in cohort if (m['scenario'],m['window_end']) in (('N0',6000),('N2-08',11000))]
                    print(f"41W estimated conditional runtime {resource['conditional_rough_seconds']/60:.1f} min",flush=True)
                    records=panel(root,digest,config,subset,phase,workers)
                    bias,conditional_gc=reporting.conditional(root,records)
                    runtime.extend(dict(m,method='CONDITIONAL-NOISE',seconds=record['seconds'])
                                   for (m,_),record in zip(subset,records))
                    decision['feasibility']=reporting.feasibility(bias,conditional_gc,tables['recovery'],tables['score'],32)
                    qualified=[row['method'] for row in decision['feasibility'] if row['passes']]
                    decision['classification']='FUSION-BIAS-VARIANCE-IMPROVEMENT' if qualified else 'NO-PRACTICAL-IMPROVEMENT'
                    stages['E']='COMPLETED'
                    if not qualified:
                        stages.update(F='DEFERRED_BY_FUSION_GATE',G='DEFERRED_BY_FUSION_GATE',H='DEFERRED_BY_FUSION_GATE')
                if desired>=3 and qualified:
                    phase='posterior-response'
                    status('RUNNING')
                    method=qualified[0]
                    decision['feedback_nomination']=method
                    print(f"41W estimated response runtime {resource['response_rough_seconds']/60:.1f} min",flush=True)
                    records=panel(root,digest,config,cohort,phase,workers,method)
                    response=pd.DataFrame([row for record in records for row in record])
                    atomic_csv(response,root/'posterior_response_curves.csv')
                    decision['response_gate']=reporting.response_gate(response,method)
                    stages['F']='COMPLETED'
                    if not all(row['passes'] for row in decision['response_gate']):
                        stages.update(G='DEFERRED_BY_POSTERIOR_RESPONSE_GATE',H='DEFERRED_BY_POSTERIOR_RESPONSE_GATE')
                    elif desired>=4:
                        phase='feedback'
                        status('RUNNING')
                        print(f"41W estimated feedback runtime {resource['feedback_rough_seconds']/60:.1f} min",flush=True)
                        records=panel(root,digest,config,cohort,phase,workers,method)
                        feedback=pd.DataFrame([row for rec in records for row in rec['rows']])
                        atomic_csv(feedback,root/'feedback_trajectories.csv')
                        atomic_csv([row for rec in records for row in rec['edge']],root/'feedback_edge_trajectories.csv')
                        atomic_csv([row for rec in records for row in rec['geometry']],root/'feedback_information.csv')
                        atomic_csv(pd.concat([tables['frequency'],pd.DataFrame([row for rec in records for row in rec['frequency']])]),
                                   root/'frequency_resolved_gc_errors.csv')
                        stages.update(G='COMPLETED',H='COMPLETED')
                decision['practical']=reporting.practical(root,tables['recovery'],feedback,bias,conditional_gc,qualified)
                atomic_csv(runtime,root/'runtime_breakdown.csv')
                if desired>=5:
                    passed=[item['method'] for item in decision['practical'] if item['passes']]
                    decision['independent_confirmation']=('DEFERRED_NO_COMPATIBLE_BASELINE_FITS' if passed else 'DEFERRED_BY_PRACTICAL_GATE')
                    if passed:
                        estimate=float(pd.read_csv(qrun.SOURCE_P/'downstream_runtime.csv').seconds.median()*8/workers)
                        resource['fresh_confirmation_baseline_fit_rough_seconds']=estimate
                        decision['frozen_confirmation_candidates']=passed
                reporting.figures(root,tables,bias,response,feedback,change)
            pending={'conditional_bias_variance':'E','posterior_response_curves':'F','feedback_trajectories':'H'}
            for filename,letter in pending.items():
                target=root/(filename+'.csv')
                if stages[letter]!='COMPLETED' and not target.exists():
                    atomic_csv([dict(status=stages[letter])],target)
            atomic_json(resource,root/'computational_resource_plan.json')
            for name in ('signatures_41v','history_41w'):
                if not all(r.s.g.A.file_hash(Path(p))==value for p,value in config[name].items()):
                    raise ValueError('A historical input was modified during 41W')
            reporting.report(root,tables,bias,decision,resource)
            atomic_json(decision,root/'decision_summary.json')
            status('COMPLETED',requested_stage=requested)
        except BaseException as exc:
            status('STOPPED',error=repr(exc))
            raise


if __name__=='__main__':
    main()
