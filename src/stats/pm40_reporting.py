"""Prespecified recovery comparisons; likelihood alone never implies success."""
import json
from pathlib import Path
import numpy as np
from src.stats.pm40_support import unit,name,jobs,atomic_csv,atomic_json
from src.stats.pm40_metrics import sensitivity,comparisons
from src.utils.pm40_environment import configure


def save(root,cfg,digest,status,error=None):
    root=Path(root);results=[]
    for item in jobs():
        value=unit(root,digest,name(item))
        if value is not None:results.append(value)
    rows=[v['row'] for v in results];pairs=sensitivity(results)
    aggregate,decision=comparisons(results,pairs,cfg,status=='COMPLETED')
    decision.update(execution_status=status,completed_runs=len(results),intended_runs=18)
    if error:decision.update(primary_diagnosis=status,reason=error)
    tables={'run_level_metrics':rows,'method_comparison':aggregate,'initialization_sensitivity':pairs,
        'A_recovery':rows,'network_recovery':rows,'state_recovery':rows,'spectral_gc_recovery':rows,'B_Q_recovery':rows,
        'convergence_summary':[dict(v['row'],**r) for v in results for r in v['history']],
        'stability_diagnostics':[dict(stage=v['row']['stage'],arm=v['row']['arm'],start=v['row']['start'],**r) for v in results for r in v['updates']],
        'runtime_summary':[{k:r[k] for k in ('stage','arm','start','runtime_seconds','CPU_seconds','smoother_calls','sweeps','stability_rejections')} for r in rows],
        'decision_summary':[decision],
        'nuisance_update_log':[dict(stage=v['row']['stage'],arm=v['row']['arm'],start=v['row']['start'],**r) for v in results for r in v['nuisance_trace']]}
    for key,value in tables.items():atomic_csv(value,root/(key+'.csv'))
    atomic_json(decision,root/'decision_details.json')
    def compare(stage,left,right):
        a,b=[next(v for v in aggregate if v['stage']==stage and v['arm']==arm) for arm in (left,right)]
        if a['n_runs']!=3 or b['n_runs']!=3:return 'UNASSESSED: not all three starts are complete.'
        fields=('median_RelErr_A','median_A_AUPRC','median_GC_AUPRC','median_state_NMSE','median_D_A')
        text='; '.join(f'{k}: {a[k]} -> {b[k]}' for k in fields)
        return text+f". All starts converged: {a['all_converged'] and b['all_converged']}."
    answers=[compare('I','A','B'),compare('I','B','C'),compare('I','C','D'),compare('II','A','D')]
    associations=[]
    for stage in ('I','II'):
        chosen=[r for r in rows if r['stage']==stage]
        if len(chosen)>2:
            ll=np.array([r['observed_loglik'] for r in chosen]);a=np.array([r['RelErr_A'] for r in chosen]);g=np.array([r['GC_AUPRC'] for r in chosen])
            corr=lambda x:float(np.corrcoef(ll,x)[0,1]) if np.std(ll)>0 and np.std(x)>0 else None
            associations.append(f'{stage}: descriptive correlation LL/A error={corr(a)}, LL/GC AUPRC={corr(g)}')
    answers.append('; '.join(associations) or 'UNASSESSED: no production fits.')
    answers.append('Between-start D_A and top-K support/GC dispersion are in initialization_sensitivity.csv. '+str(decision['stage_decisions']))
    report='# Experiment 40A — Posterior-moment blockwise two-timescale recurrent estimation\n\n'
    report+='\n\n'.join(f'{i}. {answer}' for i,answer in enumerate(answers,1))
    report+='\n\nPrimary diagnosis: '+decision['primary_diagnosis']+'.\n\n'
    report+='The approved historical standardized group-lasso objective is used in every arm, with unpenalized self groups and the historical 1e-4 ridge. Lambda fraction is 0.003 and its effective standardized penalty follows the original moment-dependent rule; it is not tuned on truth. The proximal term is a physical displacement penalty transformed into those coordinates. The existing production TRF smoother, initial-state convention, jitter and Q_FIX_010 update are retained. Historical 39B fixed-initial/no-jitter likelihood numbers are not directly compared to these fitted likelihoods.\n\n'
    report+='Stage I uses the authorized true B/Q; Stage II uses cold Theta=0 and Q=0.5I. Estimators receive no true A, latent states, or edge labels. K equals the true off-diagonal edge count for evaluation only; missed edges are fixed using the historical IND top-K ranking. Spectral GC is the unchanged production transfer measure and can include indirect paths. Primary GC uses fitted Q. Support dispersion uses deterministic top-K supports, since damped updates need not preserve exact sparse zeros.\n\n'
    report+='One A-sweep is one simultaneous A update for A/B/C and a complete cyclic traversal for D. Thus D intentionally spends more smoother calls per sweep; runtime and smoother counts are reported. Capped nonconverged fits remain descriptive and cannot qualify METHOD_PROMISING. No successful-start selection is used. Overall promising requires both stages to pass all approved criteria across three converged, stable starts. This is one synthetic dataset, not a Monte Carlo generalization claim.\n'
    (root/'scientific_report.md').write_text(report,encoding='utf8')
    figures(root,results,aggregate,pairs)
    if results:
        ref=unit(root,digest,'EVALUATION_REFERENCE');spectra_rows=[]
        for value in results:
            for i,j in ref['representative_edges']:
                for f,w in enumerate(ref['omega']):spectra_rows.append(dict(stage=value['row']['stage'],arm=value['row']['arm'],start=value['row']['start'],
                    target=i,source=j,omega=w,GC_estimate=value['spectra'][f,i,j],GC_true=ref['spectra'][f,i,j]))
        atomic_csv(spectra_rows,root/'representative_GC_spectra.csv');spectral_figure(root,results,ref)
    return decision


def figures(root,results,aggregate,pairs):
    configure()
    import matplotlib.pyplot as plt
    root=Path(root)/'plots';root.mkdir(exist_ok=True)
    methods=[('I',a) for a in 'ABCD']+[('II',a) for a in 'AD']
    for filename,metric in [('A_error_by_method','RelErr_A'),('network_AUPRC_by_method','A_AUPRC'),('GC_AUPRC_by_method','GC_AUPRC')]:
        fig,ax=plt.subplots(figsize=(9,5))
        for x,(stage,arm) in enumerate(methods):
            data=[v['row'][metric] for v in results if v['row']['stage']==stage and v['row']['arm']==arm]
            if data:ax.scatter([x]*len(data),data);ax.plot([x-.15,x+.15],[np.median(data)]*2,color='black')
        ax.set_xticks(range(6),[f'{s}/{a}' for s,a in methods]);ax.set_ylabel(metric)
        fig.tight_layout();fig.savefig(root/(filename+'.png'),dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5))
    for x,(stage,arm) in enumerate(methods):
        values=[r['D_A'] for r in pairs if r['stage']==stage and r['arm']==arm]
        if values:ax.scatter([x]*len(values),values)
    ax.set_xticks(range(6),[f'{s}/{a}' for s,a in methods]);ax.set_ylabel('Pairwise D_A')
    fig.tight_layout();fig.savefig(root/'initialization_sensitivity.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for stage,arm in methods:
        rows=[v['row'] for v in results if v['row']['stage']==stage and v['row']['arm']==arm]
        if rows:ax.scatter([r['observed_loglik'] for r in rows],[r['RelErr_A'] for r in rows],label=f'{stage}/{arm}')
    ax.set(xlabel='Observed log likelihood',ylabel='Relative A error')
    if results:ax.legend()
    fig.tight_layout();fig.savefig(root/'likelihood_vs_A_error.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5))
    for v in results:
        r=v['row'];h=v['history'];ax.plot([x['sweep'] for x in h],[max(x['d_A'],1e-16) for x in h],label=f"{r['stage']}/{r['arm']}/{r['start']}")
    ax.set(xlabel='Completed A-sweep',ylabel='Relative A change',yscale='log')
    if results:ax.legend(fontsize=6,ncol=3)
    fig.tight_layout();fig.savefig(root/'convergence_by_method.png',dpi=160);plt.close(fig)


def spectral_figure(root,results,ref):
    configure()
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(ref['representative_edges']),1,figsize=(9,3*len(ref['representative_edges'])),squeeze=False)
    for ax,(i,j) in zip(axes[:,0],ref['representative_edges']):
        ax.plot(ref['omega'],ref['spectra'][:,i,j],color='black',label='Truth')
        for stage,arm in [('I','A'),('I','D'),('II','A'),('II','D')]:
            group=[v['spectra'][:,i,j] for v in results if v['row']['stage']==stage and v['row']['arm']==arm]
            if group:ax.plot(ref['omega'],np.median(group,axis=0),label=f'{stage}/{arm} median')
        ax.set_title(f'{j} -> {i}');ax.set_ylabel('Spectral GC');ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(Path(root)/'plots/representative_GC_spectra.png',dpi=160);plt.close(fig)


def console(root,result):
    print('EXPERIMENT 40A: '+result['execution_status']);print('Primary diagnosis: '+result['primary_diagnosis'])
    if result['execution_status']=='READY_TO_RUN':print(r'.\.venv-gpu\Scripts\python.exe -u -m experiments.experiment_40a_posterior_moment_blockwise_two_timescale --workers 1')
