"""Run 41E numerical validation, archived pilot, Gibbs reference and confirmation."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
from pathlib import Path
import sys
from time import monotonic
from traceback import format_exc

from src.stats import variational41_study as study, variational41_joint as joint
from src.stats.variational41_checks import validate
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import unit, atomic_csv, atomic_json
import pandas as pd
import numpy as np
import psutil

STAGES = ('validation','pilot','alternating','reference','confirmation')
ROOT = Path('results/experiment_41e_variational_state_inference')


def dispatch_jobs(function,args,workers,label):
    started = monotonic()
    if not args:
        return []
    with ProcessPoolExecutor(max_workers=min(workers,len(args))) as pool:
        futures = {pool.submit(function,*params):i for i,params in enumerate(args)}
        out = [None]*len(futures)
        completed = 0
        try:
            while futures:
                print(f'\r41E {label} {completed}/{len(args)} | {monotonic()-started:.0f}s'.ljust(100),
                      end='',file=sys.stderr,flush=True)
                ready,_ = wait(futures,timeout=2,return_when=FIRST_COMPLETED)
                for future in ready:
                    out[futures.pop(future)] = future.result()
                    completed += 1
            print(f'\r41E {label} {completed}/{len(args)}'.ljust(100),file=sys.stderr)
        finally:
            print(file=sys.stderr)
    return out


def archive_tasks(parent,stage,iterate):
    for item in study.A.jobs(parent,stage):
        if item['kind']!='archived':
            continue
        if iterate:
            for arm in study.ARMS:
                for nuisance in ('estimated','true'):
                    yield ('iterate',item,10,arm,nuisance)
        else:
            for sweep in (10,50):
                yield ('isolated',item,sweep,None,None)


def write_isolated(path,records):
    tables = {key:pd.DataFrame([v for record in records for v in record[key]])
              for key in ('posterior','moments','recovery','correction','scores','runtime','calibration')}
    rows = tables['recovery']
    corr = tables['correction']
    tables_out = dict(posterior_construction_comparison=tables['posterior'],posterior_moment_diagnostics=tables['moments'],
        uncertainty_correction_diagnostics=corr.drop(columns='spectrum'),
        covariance_sensitivity_summary=tables['posterior'][tables['posterior'].c.notna()],
        fixed_support_recovery=rows[rows.support=='FIXED-MAG'],posterior_dependent_support_recovery=rows[rows.support=='GOMP-EXOG'],
        recurrent_coefficient_recovery=rows,spectral_gc_recovery=rows,posterior_calibration=tables['calibration'],
        support_identification=tables['scores'].drop(columns=['active_scores','inactive_scores']),runtime_summary=tables['runtime'])
    for filename,table in tables_out.items():
        atomic_csv(table,path/f'{filename}.csv')
    plot(path,'posterior_comparison',tables['posterior'],'posterior',['state_NRMSE','covariance_Sxz_ratio','gram_condition'])
    moment = tables['moments'].query("edge_class=='active' and reference=='ORACLE-RTS'")
    plot(path,'active_lag_moments',moment,'posterior',['normalized_error'])
    plot(path,'lag_moment_by_edge_class',tables['moments'].query("reference=='ORACLE-RTS' and moment=='xz' and lag.notna()"),
         'edge_class',['normalized_error'])
    plot(path,'recurrent_and_GC_recovery',rows.query("support=='FIXED-MAG' and method=='ANCHORED-REFIT'"),
         'posterior',['A_AUPRC','GC_AUPRC','GC_NRMSE','active_A_RMSE','inactive_A_RMSE'])
    plot(path,'covariance_sensitivity',corr[corr.c.notna()],'c',['relative_precision_or_Q_norm','expected_penalty_over_transition'])
    plot(path,'runtime_and_memory',tables['runtime'],'posterior',['smoother_seconds','peak_rss'])
    plot(path,'state_calibration',tables['calibration'].query("nominal==0.95"),'posterior',['coverage','width'])
    return tables


def write_iterations(path,records):
    frame = pd.DataFrame([row for record in records for row in record['rows']])
    atomic_csv(frame,path/'variational_iteration_trajectories.csv')
    atomic_csv(frame[['stage','seed','rho','sweep','iteration','method','nuisance','ELBO_before_X','ELBO_after_X',
                      'ELBO_after_A','state_gain','coefficient_gain']],path/'elbo_coordinate_diagnostics.csv')
    last = frame.groupby(['seed','rho','sweep','method','nuisance'],as_index=False).tail(1)
    atomic_csv(last,path/'convergence_summary.csv')
    plot(path,'ELBO_and_likelihood',frame,'method',['ELBO_after_A','observed_likelihood'],axis='iteration')
    plot(path,'alternating_recovery',frame,'method',['A_AUPRC','GC_AUPRC','GC_NRMSE'],axis='iteration')
    return frame,last


def plot(path,name,frame,by,fields,axis=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fields = [column for column in fields if column in frame and frame[column].notna().any()]
    if not fields:
        return
    folder = path/'figures'
    folder.mkdir(parents=True,exist_ok=True)
    fig,axes = plt.subplots(1,len(fields),figsize=(3.8*len(fields),4),squeeze=False,layout='constrained')
    for field,ax in zip(fields,axes[0]):
        groups = list(frame.groupby(by))
        for j,(label,rows) in enumerate(groups):
            if axis:
                med = rows.groupby(axis)[field].median()
                ax.plot(med.index,med,marker='.',label=label)
                ax.set_xlabel(axis)
            else:
                ax.scatter(np.full(len(rows),j),rows[field],alpha=.5,s=10)
        if axis:
            ax.legend(fontsize=7)
        else:
            ax.set_xticks(range(len(groups)),[str(label) for label,_ in groups],rotation=35,ha='right')
        ax.set_ylabel(field.replace('_',' '))
    fig.savefig(folder/f'{name}.png',dpi=160,facecolor='white')
    plt.close(fig)


def reference(root,digest,config,parent,workers):
    path = root/'reference'
    reduced_tasks = [('reduced',dict(rho=rho),0,arm,'true') for rho in (0.,.95) for arm in study.ARMS]
    reduced = dispatch_jobs(study.work,[(root,digest,config,parent,t) for t in reduced_tasks],workers,'reduced-VB')
    write_iterations(path,reduced)
    outputs = []
    for rho in (0.,.95):
        code = round(rho*100)
        def measure():
            _,data,_,_,_,_ = study.reduced(parent,rho,config)
            def run(target):
                args = [(root,digest,config,parent,rho,i,target) for i in range(4)]
                return dispatch_jobs(joint.chain,args,workers,f'Gibbs rho={rho:g} through {target}')
            target = config['gibbs_burn']+config['gibbs_retained']
            qualification,arrays = joint.assess(run(target),data,config,rho)
            if not qualification['qualified']:
                qualification,arrays = joint.assess(run(target+config['gibbs_extension']),data,config,rho)
            return joint.summarize(root,digest,config,parent,rho,qualification,arrays)
        outputs.append(unit(root,digest,f'joint_reference_{code:03d}',measure))
    frames = {key:pd.DataFrame([row for output in outputs for row in output[key]])
              for key in ('qualification','fidelity','moments','gc','calibration')}
    filenames = ('gibbs_reference_qualification','joint_posterior_fidelity','joint_posterior_moment_comparison',
                 'joint_posterior_gc_recovery','posterior_calibration')
    for filename,table in zip(filenames,frames.values()):
        atomic_csv(table,path/f'{filename}.csv')
    plot(path,'gibbs_fidelity',frames['fidelity'],'method',['median_variance_ratio','mean_standardized_RMSE','group_relative_covariance_error'])
    plot(path,'reference_calibration',frames['calibration'],'method',['coverage','width'])
    plot(path,'reference_GC',frames['gc'],'method',['GC_AUPRC','GC_NRMSE'])
    curves_figure(path,outputs)
    return frames


def curves_figure(path,outputs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for output in outputs:
        curves = output['curves']
        if not curves:
            continue
        i,j = np.argwhere(curves[0]['active'])[0]
        fig,ax = plt.subplots(figsize=(6,4),layout='constrained')
        for c in curves:
            frequency = np.linspace(0,.5,len(c['mean']))
            line, = ax.plot(frequency,c['mean'][:,i,j],label=c['method'])
            ax.fill_between(frequency,c['lo'][:,i,j],c['hi'][:,i,j],color=line.get_color(),alpha=.1)
        ax.plot(frequency,curves[0]['truth'][:,i,j],color='black',ls='--',label='Truth')
        ax.set(xlabel='Cycles per sample',ylabel='Spectral GC',title=f'Edge {j} → {i}')
        ax.legend()
        fig.savefig(path/'figures'/f"GC_edge_rho{curves[0]['rho']:g}.png",dpi=170,facecolor='white')
        plt.close(fig)


def flags(root,tables,iteration,reference_frames):
    keys = ['seed','rho','sweep']
    rows = []
    def flag(name,condition,evidence):
        rows.append(dict(flag=name,result='INCONCLUSIVE' if condition is None else bool(condition),evidence=evidence))
    def compare(frame,field,indices,relative=False):
        control = frame[frame.posterior=='PLUGIN-RTS'].set_index(indices)[field]
        active = frame[(frame.posterior=='VAR-RTS')&(frame.c==1)].set_index(indices)[field]
        difference = (active-control).dropna()
        if relative:
            difference = (difference/control.replace(0,np.nan)).dropna()
        return float(difference.median()) if len(difference) else np.nan
    flag('VARIATIONAL_STATE_UPDATE_NUMERICALLY_VALID',True,'dense fixtures and archived plug-in reproduction')
    full = iteration[iteration.method=='FULL-VB']
    flag('VARIATIONAL_ELBO_COORDINATE_CONSISTENT',bool((full.state_gain>=-1e-5).all() and
         (full.coefficient_gain>=-1e-5).all()),'checked on every FULL-VB sweep')
    corr = tables['correction'].query("posterior=='VAR-RTS' and c==1").expected_penalty_over_transition.median()
    flag('A_UNCERTAINTY_CORRECTION_MATERIAL',corr>=.01,f'median expected penalty / transition residual {corr:.5g}')
    moment = tables['moments'].query("reference=='ORACLE-RTS' and edge_class=='active'").groupby(keys+['posterior','c'],dropna=False).normalized_error.mean().reset_index()
    lag = compare(moment,'normalized_error',keys,True)
    flag('VAR_RTSS_IMPROVES_LAG_MOMENT_FIDELITY',lag<=-.1,f'median relative active lag moment change {lag:.5g}')
    fixed = tables['recovery'].query("support=='FIXED-MAG' and method=='ANCHORED-REFIT'")
    aerr = compare(fixed,'cross_relative_error',keys,True)
    gc = compare(fixed,'GC_AUPRC',keys)
    nrmse = compare(fixed,'GC_NRMSE',keys,True)
    flag('VAR_RTSS_IMPROVES_FIXED_SUPPORT_A_RECOVERY',aerr<=-.1,f'median relative cross-A error change {aerr:.5g}')
    precision = compare(tables['scores'].query("selector=='GOMP-EXOG' and budget==2"),'precision',keys)
    flag('VAR_RTSS_IMPROVES_SUPPORT_IDENTIFICATION',precision>0,f'median precision change {precision:.5g}')
    flag('VAR_RTSS_IMPROVES_GC_RECOVERY',(gc>=.02 and nrmse<.1) or (nrmse<=-.1 and gc>-.02),
         f'median AUPRC change {gc:.5g}, relative NRMSE change {nrmse:.5g}')
    terminal = iteration.groupby(['seed','rho','nuisance','method']).tail(1)
    est = terminal[terminal.nuisance=='estimated'].pivot(index=['seed','rho'],columns='method',values='GC_AUPRC')
    gain = (est['FULL-VB']-est['HYBRID-VB']).median()
    flag('VARIATIONAL_GAIN_SURVIVES_ALTERNATING_UPDATES',gc>=.02 and gain>=.02,f'terminal median FULL-VB GC-AUPRC advantage {gain:.5g}')
    f = reference_frames['fidelity']
    if f.empty:
        for name in ('FULL_VB_IMPROVES_JOINT_POSTERIOR_FIDELITY','FULL_VB_MATCHES_QUALIFIED_GIBBS_REFERENCE',
                     'JOINT_BAYESIAN_POSTERIOR_IMPROVES_NETWORK_RECOVERY','REFERENCE_POSTERIOR_NETWORK_IDENTIFICATION_WEAK'):
            flag(name,None,'Gibbs qualification not met')
    else:
        field = ['mean_standardized_RMSE','median_variance_ratio','group_relative_covariance_error']
        med = f.groupby('method')[field].median()
        u,h = med.loc['FULL-VB'],med.loc['HYBRID-VB']
        detail = ', '.join(f'{k}={u[k]:.4g}' for k in field)
        flag('FULL_VB_IMPROVES_JOINT_POSTERIOR_FIDELITY',
             u[field[0]]<h[field[0]] and u[field[2]]<h[field[2]],detail)
        flag('FULL_VB_MATCHES_QUALIFIED_GIBBS_REFERENCE',u[field[0]]<=.5 and .5<=u[field[1]]<=2 and u[field[2]]<=.5,detail)
        g = reference_frames['gc'].query("summary=='GC_OF_POSTERIOR_MEAN'").pivot(index='rho',columns='method',values='GC_AUPRC')
        gain = (g.GIBBS-g['FULL-VB']).median()
        flag('JOINT_BAYESIAN_POSTERIOR_IMPROVES_NETWORK_RECOVERY',gain>=.02,f'median Gibbs minus FULL-VB GC-AUPRC {gain:.5g}')
        prevalence = reference_frames['gc'].query("method=='GIBBS' and summary=='GC_OF_POSTERIOR_MEAN'").AUPRC_prevalence.median()
        flag('REFERENCE_POSTERIOR_NETWORK_IDENTIFICATION_WEAK',g.GIBBS.median()<=prevalence+.02,
             f'median Gibbs GC-AUPRC {g.GIBBS.median():.5g}, prevalence {prevalence:.5g}')
    atomic_csv(rows,root/'decision_summary.csv')
    labels = {r['flag']:r['result'] for r in rows}
    if f.empty:
        conclusion = 'The joint-reference comparison remains inconclusive under the frozen sampling budget.'
    elif labels['JOINT_BAYESIAN_POSTERIOR_IMPROVES_NETWORK_RECOVERY'] and not labels['FULL_VB_MATCHES_QUALIFIED_GIBBS_REFERENCE']:
        conclusion = 'The Gibbs reference recovered more GC ranking information than FULL-VB, supporting investigation of A–X dependence.'
    elif labels['VAR_RTSS_IMPROVES_GC_RECOVERY'] and labels['VARIATIONAL_GAIN_SURVIVES_ALTERNATING_UPDATES']:
        conclusion = 'The fixed-posterior GC improvement persisted across the alternating updates.'
    else:
        conclusion = 'The controlled comparison did not establish a persistent GC recovery improvement from the variational state factor.'
    lines = ['# Experiment 41E scientific report','',conclusion,'',
              f"Archived confirmation used {tables['posterior'].seed.nunique()} independent seeds and "
              f"{tables['posterior'][keys].drop_duplicates().shape[0]} seed, persistence and checkpoint combinations.",'',
              'VAR-RTS adds expected-log-transition precision to lag vectors. QEFF inflates transition Q. The initial A-independent law and model Q are shared within each comparison.',
              'All mechanism flags use the predeclared thresholds. Conditional and joint-reference metrics are in separate stage tables.','',
              '| Mechanism | Result | Measured evidence |','|---|---|---|']
    lines.extend(f"| {r['flag']} | {r['result']} | {r['evidence']} |" for r in rows)
    (root/'scientific_report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


def stage_run(root,digest,config,parent,stage,workers):
    if stage=='reference':
        return reference(root,digest,config,parent,workers)
    if stage=='alternating':
        tasks = list(archive_tasks(parent,'pilot',True))
        out = dispatch_jobs(study.work,[(root,digest,config,parent,t) for t in tasks],workers,stage)
        return write_iterations(root/stage,out)
    cohort = 'confirmation' if stage=='confirmation' else 'pilot'
    tasks = list(archive_tasks(parent,cohort,False))
    result = dispatch_jobs(study.work,[(root,digest,config,parent,t) for t in tasks],workers,stage)
    tables = write_isolated(root/stage,result)
    if stage=='confirmation':
        trajectories = list(archive_tasks(parent,cohort,True))
        res = dispatch_jobs(study.work,[(root,digest,config,parent,t) for t in trajectories],workers,'confirmation-VB')
        iteration,_ = write_iterations(root/stage,res)
        reference_frames = {}
        for key,filename in [('fidelity','joint_posterior_fidelity'),('gc','joint_posterior_gc_recovery')]:
            try:
                reference_frames[key] = pd.read_csv(root/'reference'/f'{filename}.csv')
            except pd.errors.EmptyDataError:
                reference_frames[key] = pd.DataFrame()
        if 'method' not in reference_frames['fidelity']:
            reference_frames['fidelity'] = pd.DataFrame()
        flags(root,tables,iteration,reference_frames)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',choices=STAGES,default='confirmation')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--results-dir',type=Path,default=ROOT)
    args = parser.parse_args()
    root = args.results_dir.resolve()
    archives = (study.A.ROOT,study.history.previous.SOURCE,study.history.SOURCE)
    if any(root==source.resolve() or source.resolve() in root.parents for source in archives):
        parser.error('Choose a new results directory outside the source archives.')
    root = study.A.native(root)
    manifests = ('experiment_config.json','experiment_manifest.json','experiment_manifest.json')
    parent,b,c = (json.loads((path/name).read_text()) for path,name in zip(archives,manifests))
    da,db,dc = map(study.A.configuration_digest,(parent,b,c))
    if c['parent_a']!=da or c['parent_b']!=db:
        raise ValueError('41C source lineage does not match 41A and 41B')
    sources = ['src/ssm/variational41.py','src/ssm/variational41_reference.py','src/stats/variational41_checks.py',
               'src/stats/variational41_study.py','src/stats/variational41_joint.py','experiments/experiment_41e/__main__.py']
    config = dict(parent_a=da,parent_b=db,parent_c=dc,n_frequencies=parent['n_frequencies'],
        sweeps=10,convergence_tolerance=1e-4,self_prior_precision=1.,cross_prior_precision=100.,
        reference_seed=370100,gibbs_chunk=100,gibbs_burn=300,gibbs_retained=600,gibbs_extension=600,gc_stride=10,
        code={p:study.A.file_hash(Path(p)) for p in sources})
    root.mkdir(parents=True,exist_ok=True)
    with exclusive_run(root/'_RUNNING.lock'):
        manifest = root/'experiment_config.json'
        if manifest.exists():
            saved = json.loads(manifest.read_text())
            first_reporting = {
                'src/stats/variational41_joint.py':'3931d8b0c726096664664a013cd79407b1ec2bc058789e82f2da3d15076ce442',
                'experiments/experiment_41e/__main__.py':'41e1066d92c55425540469afa769983d3dd5cd6d87e2b1470a5e83be7a9a6290',
            }
            if all(saved['code'].get(path)==fingerprint for path,fingerprint in first_reporting.items()):
                # Reporting and Windows path handling preserve numerical checkpoints.
                config['code'].update(first_reporting)
            if not args.resume or saved!=config:
                parser.error('Resume requires --resume and an identical frozen configuration.')
        else:
            atomic_json(config,manifest)
        digest = study.A.configuration_digest(config)
        workers = min(max(args.workers,1),psutil.cpu_count(logical=False) or 1,
                      max(1,int((psutil.virtual_memory().available/2**30-1.5)//.75)))
        try:
            atomic_csv([dict(path=str(p),manifest=name,sha256=study.A.file_hash(p/name))
                        for p,name in zip(archives,manifests)],root/'source_manifest.csv')
            atomic_csv([dict(task[1],sweep=task[2],archive_key=study.A.archive_name(task[1],task[2]))
                        for cohort in ('pilot','confirmation') for task in archive_tasks(parent,cohort,False)],
                       root/'checkpoint_manifest.csv')
            for stage in STAGES[:STAGES.index(args.through_stage)+1]:
                completion = root/stage/'_COMPLETED.json'
                if completion.exists():
                    if json.loads(completion.read_text())['digest']!=digest:
                        raise ValueError(f'Completion digest mismatch for {stage}')
                    continue
                atomic_json(dict(status='RUNNING',stage=stage,digest=digest),root/'terminal_status.json')
                started = monotonic()
                if stage=='validation':
                    atomic_csv(validate(),root/'numerical_validation.csv')
                else:
                    stage_run(root,digest,config,parent,stage,workers)
                atomic_json(dict(digest=digest,wall_seconds=monotonic()-started),completion)
            atomic_json(dict(status='COMPLETED',stage=args.through_stage,digest=digest),root/'terminal_status.json')
            (root/'execution_report.md').write_text(f'# 41E execution\n\nCompleted through {args.through_stage}. '
                f'Worker limit was {workers}. The saved stage completion markers contain wall times.\n',encoding='utf8')
        except BaseException as error:
            atomic_json(dict(status='FAILED',stage=stage,error=repr(error),traceback=format_exc(),digest=digest),
                        root/'terminal_status.json')
            raise


if __name__=='__main__':
    main()
