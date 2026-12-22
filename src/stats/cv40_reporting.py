"""40B trajectory and paired converged-solution reporting."""
import numpy as np
from src.stats.cv40_support import jobs, name, unit, atomic_csv, atomic_json, SENSITIVITY
from src.stats.pm40_metrics import sensitivity

METRICS=('RelErr_A','A_AUPRC','GC_AUPRC','state_NMSE')

def paired_finals(finals,cfg):
    result=[]
    for stage in ('I','II'):
        for start in range(3):
            a,c=[finals.get(f'FIT_{stage}_{arm}_s{start}') for arm in 'AC']
            row=dict(stage=stage,start=start,classification='UNASSESSED')
            if a and c:
                da=float(np.linalg.norm(a['param']['A']-c['param']['A'])/(1+np.linalg.norm(a['param']['A'])))
                dl=abs(a['row']['observed_loglik']-c['row']['observed_loglik'])
                s,t=a['top_K_support'],c['top_K_support']
                jaccard=float(1-(s&t).sum()/max(1,(s|t).sum()))
                classification='INDETERMINATE'
                if da>1e-3 or jaccard>=cfg['material_support_jaccard']:
                    classification='DIFFERENT_FINAL_BASINS'
                elif da<1e-3 and dl<.1:
                    classification='SAME_FINAL_BASIN'
                row.update(D_A=da,absolute_likelihood_difference=dl,support_Jaccard_distance=jaccard,
                    GC_spectrum_distance=float(np.linalg.norm(a['spectra']-c['spectra'])/(1+np.linalg.norm(a['spectra']))),
                    classification=classification)
            result.append(row)
    return result

def conflict(values):
    rows=[]
    for value in values:
        points=value['trajectory']
        ll=np.array([r['observed_loglik'] for r in points])
        a=np.array([r['RelErr_A'] for r in points])
        gc=np.array([r['GC_AUPRC'] for r in points])
        def correlation(y):
            return float(np.corrcoef(ll,y)[0,1]) if len(ll)>1 and np.ptp(ll)>0 and np.ptp(y)>0 else None
        ca,cg=correlation(a),correlation(gc)
        a_conflict=bool(ll[-1]>ll[0] and a[-1]>a[0] and ca is not None and ca>0)
        gc_conflict=bool(ll[-1]>ll[0] and gc[-1]<gc[0] and cg is not None and cg<0)
        rows.append(dict(run=points[0]['run'],samples=len(points),corr_LL_A_error=ca,corr_LL_GC_AUPRC=cg,
            delta_LL=float(ll[-1]-ll[0]),delta_A_error=float(a[-1]-a[0]),delta_GC_AUPRC=float(gc[-1]-gc[0]),
            A_recovery_conflict=a_conflict,GC_recovery_conflict=gc_conflict,LIKELIHOOD_RECOVERY_CONFLICT=a_conflict or gc_conflict))
    return rows

def decisions(finals,pairs,paired,trajectory,cfg,finished):
    def gains(rows_a,rows_c):
        a,c=[{k:float(np.median([r[k] for r in rows])) for k in METRICS} for rows in (rows_a,rows_c)]
        return dict(relative_A=(a['RelErr_A']-c['RelErr_A'])/max(a['RelErr_A'],1e-30),
            A_AUPRC=c['A_AUPRC']-a['A_AUPRC'],GC_AUPRC=c['GC_AUPRC']-a['GC_AUPRC'],
            state_NMSE_ratio=c['state_NMSE']/max(a['state_NMSE'],1e-30))
    def material(g):
        return g['relative_A']>=cfg['material_relative_A_gain'] or max(g['A_AUPRC'],g['GC_AUPRC'])>=cfg['material_AP_gain']
    results=[]
    for stage in ('I','II'):
        rows=dict()
        for arm in 'AC':
            rows[arm]=[value['row'] for value in finals.values() if value['row']['stage']==stage and value['row']['arm']==arm]
        r=dict(stage=stage,converged_A=len(rows['A']),converged_C=len(rows['C']),
            status='CONVERGENCE_NOT_RESOLVED' if finished else 'UNASSESSED',beneficial=None)
        if all(len(rows[arm])==3 for arm in 'AC'):
            g=gains(rows['A'],rows['C'])
            da,dc=[float(np.median([p['D_A'] for p in pairs if p['stage']==stage and p['arm']==arm])) for arm in 'AC']
            stable=all(x['spectral_radius']<.995 for arm in 'AC' for x in rows[arm])
            beneficial=stable and min(g[k] for k in ('relative_A','A_AUPRC','GC_AUPRC'))>0 and g['state_NMSE_ratio']<=1+cfg['latent_NMSE_tolerance'] and dc<=da
            index={(x['sweep'],x['arm'],x['start']):x for x in trajectory if x['stage']==stage and 'eta' not in x}
            early=[]
            for sweep in sorted({k[0] for k in index if k[0]>0}):
                if sweep>=min(x['sweep'] for arm in 'AC' for x in rows[arm]):
                    continue
                if all((sweep,arm,i) in index for arm in 'AC' for i in range(3)):
                    early.append(dict(sweep=sweep,**gains(*[[index[sweep,arm,i] for i in range(3)] for arm in 'AC'])))
            favorable=[e for e in early if material(e) and min(e[k] for k in ('relative_A','A_AUPRC','GC_AUPRC'))>0
                and e['state_NMSE_ratio']<=1+cfg['latent_NMSE_tolerance']]
            decayed=any(e['relative_A']-g['relative_A']>=cfg['material_relative_A_gain'] or
                max(e[k]-g[k] for k in ('A_AUPRC','GC_AUPRC'))>=cfg['material_AP_gain'] for e in favorable)
            same=all(p['classification']=='SAME_FINAL_BASIN' for p in paired if p['stage']==stage)
            status='NO_MATERIAL_CONVERGED_ADVANTAGE'
            if beneficial and material(g):
                status='PROXIMAL_ADVANTAGE_DECAYS_BUT_REMAINS' if decayed else 'PERSISTENT_CONVERGED_IMPROVEMENT'
            elif favorable and same and not material(g):
                status='TRANSIENT_EARLY_STOPPING_BENEFIT'
            r.update(status=status,beneficial=beneficial,final_gains=g,median_D_A_baseline=da,median_D_A_proximal=dc,
                all_stable=stable,intermediate_gains=early)
        results.append(r)
    return results

def save(root,cfg,digest,status,error=None):
    values=[unit(root,digest,name(item)) for item in jobs()]
    values=[v for v in values if v is not None]
    primary=[v for v in values if 'eta' not in v['final']['row']]
    finals={v['final']['row']['run']:v['final'] for v in primary if v['final']['row']['converged']}
    trajectory=[r for v in values for r in v['trajectory']]
    runtime=[v['runtime'] for v in values]
    paired=paired_finals(finals,cfg)
    pairs=sensitivity(list(finals.values()))
    conflicts=conflict(values)
    assessments=decisions(finals,pairs,paired,trajectory,cfg,status=='COMPLETED')
    sensitivity_rows=[]
    for eta,gamma in SENSITIVITY:
        run='FIT_I_C_s0' if (eta,gamma)==(.25,.10) else name(dict(eta=eta,gamma=gamma))
        matching=[v for v in values if v['final']['row']['run']==run]
        if matching:
            for point in matching[0]['trajectory']:
                if point['sweep']<=300:
                    sensitivity_rows.append(dict(point,eta=eta,gamma=gamma,primary_reused=run=='FIT_I_C_s0',
                        sensitivity_endpoint=point['sweep']==min(300,matching[0]['final']['row']['sweep'])))
    details=dict(execution_status=status,stage_decisions=assessments,reason=error,
        completed_run_units=len(values),primary_expected=12,strictly_converged_primary=len(finals),
        likelihood_recovery_conflict_runs=[r['run'] for r in conflicts if r['LIKELIHOOD_RECOVERY_CONFLICT']])
    atomic_json(details,root/'decision_details.json')
    tables=dict(trajectory_metrics=trajectory,final_converged_metrics=[v['row'] for v in finals.values()],
        convergence_summary=[dict(v['final']['row'],last_sweep_diagnostics=v['history'][-1] if v['history'] else {},
            rejected_updates=v['final']['row']['stability_rejections']) for v in values],
        same_start_final_comparison=paired,initialization_sensitivity=pairs,sensitivity_analysis=sensitivity_rows,
        likelihood_recovery_conflict=conflicts,decision_summary=assessments,runtime_summary=runtime)
    for key,rows in tables.items():
        atomic_csv(rows,root/(key+'.csv'))
    report=['# Experiment 40B',f'Execution status is {status}.',
        'Only converged same-start final fits enter the primary comparisons. Sweep-limited endpoints remain in the trajectory tables.']
    for r in assessments:
        report.append(f"Stage {r['stage']} is {r['status']}. Baseline and proximal converged starts: {r['converged_A']}/3 and {r['converged_C']}/3.")
        if r['beneficial'] is not None:
            report.append(f"Benefit gate passed: {r['beneficial']}. Median recovery changes: {r['final_gains']}.")
    report.append('Likelihood–recovery conflict runs: '+str(details['likelihood_recovery_conflict_runs']))
    report.append('The shared diagnostic objective scores the refreshed posterior transition loss with historical group and ridge penalties. The step-specific proximal penalty is excluded. Objective values across refreshed posteriors are descriptive.')
    report.append('40A retained endpoint states and recorded sweep histories. Earlier requested metrics are reconstructed from the original starts and verified against the recorded update history. Primary continuation starts from the saved 40A endpoints. The matching sensitivity setting reuses the primary trajectory through at most sweep 300.')
    (root/'scientific_report.md').write_text('\n\n'.join(report)+'\n',encoding='utf8')
    figures(root,trajectory,finals)
    return details

def figures(root,trajectory,finals):
    from src.utils.cv40_environment import configure
    configure()
    import matplotlib.pyplot as plt
    primary=[r for r in trajectory if 'eta' not in r]
    for filename,metric in [('A_error','RelErr_A'),('A_AUPRC','A_AUPRC'),('GC_AUPRC','GC_AUPRC'),('state_NMSE','state_NMSE'),('likelihood','observed_loglik')]:
        fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
        for stage,ax in zip(('I','II'),axes):
            for run in sorted({r['run'] for r in primary if r['stage']==stage}):
                points=sorted([r for r in primary if r['run']==run],key=lambda r:r['sweep'])
                ax.plot([r['sweep'] for r in points],[r[metric] for r in points],'.-',label=run.removeprefix('FIT_'))
            ax.set(title=f'Stage {stage}',xlabel='Sweep',ylabel=metric)
            if ax.lines:
                ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(root/'plots'/(filename+'_vs_sweep.png'),dpi=140)
        plt.close(fig)
    fig,ax=plt.subplots()
    for stage in ('I','II'):
        for arm in 'AC':
            rows=[r for r in primary if r['stage']==stage and r['arm']==arm]
            if rows:
                ax.scatter([r['observed_loglik'] for r in rows],[r['RelErr_A'] for r in rows],label=f'{stage}/{arm}',s=12)
    ax.set(xlabel='Observed log likelihood',ylabel='Relative A error')
    if primary:
        ax.legend()
    fig.tight_layout()
    fig.savefig(root/'plots/likelihood_vs_A_error.png',dpi=140)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,metric in zip(axes,METRICS):
        for stage in ('I','II'):
            for start in range(3):
                a,c=[finals.get(f'FIT_{stage}_{arm}_s{start}') for arm in 'AC']
                if a and c:
                    ax.plot([0,1],[a['row'][metric],c['row'][metric]],'o-',label=f'{stage}/s{start}')
        ax.set_xticks([0,1],['Baseline','Proximal'])
        ax.set_title(metric)
        if ax.lines:
            ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(root/'plots/baseline_vs_proximal_final.png',dpi=140)
    plt.close(fig)

def console(root,result):
    print('40B '+result['execution_status'])
    if result['execution_status']=='READY_TO_RUN':
        print(r'.\.venv-gpu\Scripts\python.exe -u -m experiments.experiment_40b_converged_proximal_two_timescale --workers 1')
