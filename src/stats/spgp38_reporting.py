"""Paired cluster summaries, honest gates and mechanism-specific staged diagnoses."""
import json
import numpy as np
import pandas as pd
from src.stats.spgp38_support import *
from src.stats.spgp38_workflow import support_metrics,technically_valid
from src.stats.intg38_reporting import METRICS as OLD_METRICS
from src.utils.qshrink38_io import unit,atomic_csv,atomic_json

IDENTIFIERS=['scope','network_seed','replicate','rho_u','method','eta','data_seed','input_seed','process_seed','observation_seed']


def write(rows,path,columns=None):
    atomic_csv(rows if len(rows) else pd.DataFrame(columns=columns or IDENTIFIERS),path)


def final_gates(frame,clusters,support,stage,complete):
    checks=[]; stage_diagnoses=[]
    if frame.empty:
        return 'INCONCLUSIVE',checks,stage_diagnoses
    for scope in ('DEV','CONF'):
        for rho in (0.,.95):
            f=frame[(frame.scope==scope)&(frame.rho_u==rho)]
            by={k:v for k,v in f.groupby('method')}
            if not all(k in by and len(by[k])==9 for k in (M0,M1,M2)):
                continue
            b,d,g=[by[k].mean(numeric_only=True) for k in (M0,M1,M2)]
            technical=technically_valid(by[M2].to_dict('records'),9) and by[M2].converged.sum()>=8
            c=clusters[(clusters.scope==scope)&(clusters.rho_u==rho)]
            consistent=True
            for metric in ('A_active_RMSE','GC_NRMSE'):
                p=c.pivot(index='network_seed',columns='method',values=metric)
                consistent &= len(p)==3 and (p[M2]<p[M0]).all()
            pooled=support[(support.scope==scope)&(support.rho_u==rho)]
            network=pooled.groupby('network_seed')[['active_retained','active_total']].sum()
            support_ok=bool(pooled.active_retained.sum()/pooled.active_total.sum()>=.95 and (network.active_retained/network.active_total).min()>=.90)
            gates=dict(technical=bool(technical),support_transfer=support_ok,active_A=bool(g.A_active_RMSE<=.9*b.A_active_RMSE),
                null_A=bool(g.A_zero_RMSE<=1.1*b.A_zero_RMSE),B_preserved=bool(g.B_RMSE<=1.1*b.B_RMSE),
                state_preserved=bool(g.state_MSE<=1.05*b.state_MSE),GC_NRMSE=bool(g.GC_NRMSE<b.GC_NRMSE),
                GC_AUPRC=bool(g.GC_AUPRC>=b.GC_AUPRC-.02),FP_mass_vs_dense=bool(g.FP_GC_MASS_FRACTION<d.FP_GC_MASS_FRACTION),
                FP_energy_mean=bool(g.FP_GC_ENERGY_MEAN<=1.1*b.FP_GC_ENERGY_MEAN),
                FP_energy_q95=bool(g.FP_GC_ENERGY_Q95<=1.1*b.FP_GC_ENERGY_Q95),
                network_consistency=bool(consistent))
            status=dict(scope=scope,rho_u=rho,**gates,passed=all(gates.values()),
                GC_AUPRC_strong=bool(g.GC_AUPRC>b.GC_AUPRC),LGC_used_in_gates=False,
                FP_mass_vs_baseline_strong=bool(g.FP_GC_MASS_FRACTION<b.FP_GC_MASS_FRACTION),
                native_coverage_status='NATIVE_UQ_SEVERELY_UNDERDISPERSED' if g.A_coverage_95_active<.5 and g.z_error_SD_active>2 else
                    'NATIVE_UQ_IMPROVED' if g.A_coverage_95_active>=b.A_coverage_95_active+.02 else
                    'NATIVE_UQ_WORSE' if g.A_coverage_95_active<=b.A_coverage_95_active-.02 else 'NATIVE_UQ_SIMILAR')
            checks.append(status)
            if not stage.empty:
                s=stage[(stage.scope==scope)&(stage.rho_u==rho)].groupby('stage').mean(numeric_only=True)
                stage_pass={}
                for label in ('A_ONLY','A_B','A_B_Q'):
                    if label not in s.index:
                        stage_pass[label]=False; continue
                    r=s.loc[label]
                    stage_pass[label]=bool(r.A_active_RMSE<=.9*b.A_active_RMSE and r.A_zero_RMSE<=1.1*b.A_zero_RMSE
                        and r.B_RMSE<=1.1*b.B_RMSE and r.GC_NRMSE<b.GC_NRMSE and r.GC_AUPRC>=b.GC_AUPRC-.02)
                cause='Q_FEEDBACK_PERSISTS' if stage_pass.get('A_B') and not stage_pass.get('A_B_Q') else (
                    'A_B_COMPENSATION_PERSISTS' if stage_pass.get('A_ONLY') and not stage_pass.get('A_B') else 'NO_ISOLATED_STAGE_RELEASE_FAILURE')
                stage_diagnoses.append(dict(scope=scope,rho_u=rho,diagnosis=cause,**{k+'_passed':v for k,v in stage_pass.items()}))
    if not complete or len(checks)!=4 or not all(r['technical'] for r in checks):
        diagnosis='INCONCLUSIVE'
    elif not all(r['support_transfer'] for r in checks):
        diagnosis='SUPPORT_TRANSFER_FAILURE'
    elif all(r['passed'] for r in checks):
        diagnosis='SPARSE_TEMPERED_GP_SUPPORTED'
    elif any(r['diagnosis']=='Q_FEEDBACK_PERSISTS' for r in stage_diagnoses):
        diagnosis='Q_FEEDBACK_PERSISTS'
    elif any(r['diagnosis']=='A_B_COMPENSATION_PERSISTS' for r in stage_diagnoses):
        diagnosis='A_B_COMPENSATION_PERSISTS'
    elif any(not r['null_A'] or not r['FP_energy_mean'] or not r['FP_energy_q95'] or not r['FP_mass_vs_dense'] for r in checks):
        diagnosis='TEMPERING_FAILS_TO_CONTROL_NULL_LEAKAGE'
    elif any(r['active_A'] or r['GC_NRMSE'] for r in checks):
        diagnosis='SPARSE_TEMPERED_GP_PARTIAL_SUCCESS'
    else:
        diagnosis='SPARSE_GP_NO_MATERIAL_GAIN'
    return diagnosis,checks,stage_diagnoses


def save_results(root,cfg,digest,status,reason=None,plots=False):
    selected_path=root/'selected_kernel.json'; selection=json.loads(selected_path.read_text()) if selected_path.exists() else {}
    selected=selection.get('eta'); records=[]; support=[]; edges=[]; coeff=[]; groups=[]; traces=[]; boundaries=[]; costs=[]; oracle=[]
    for scope in ('DEV','CONF'):
        for n,rep,rho in cases(scope):
            k=key(n,rep,rho); d=unit(root,digest,'DATA_'+k)
            s=unit(root,digest,'S_'+k)
            if d and s:
                support.append(dict(metadata(n,rep,rho,M2,selected),**support_metrics(s,d['data']['mask'])))
            names=['B_'+k,'D_'+k]+[candidate_name(n,rep,rho,e) for e in ETAS]
            for name in names:
                v=unit(root,digest,name)
                if not v:
                    continue
                row={**v['row'],**v['meta']}; is_candidate=row['method']==M2
                row['frozen_comparison']=bool(not is_candidate or selected is not None and row['eta']==selected)
                if s and d:
                    row.update(support_metrics(s,d['data']['mask']))
                records.append(row)
                meta={**v['meta'],'frozen_comparison':row['frozen_comparison']}
                edges.extend(dict(meta,**r) for r in v.get('edge_gc',[]))
                coeff.extend(dict(meta,**r) for r in v.get('coverage',[]))
                groups.extend(dict(meta,**r) for r in v.get('group_coverage',[]))
                if row['frozen_comparison']:
                    diagnostics={r['iteration']:r for r in v.get('checkpoint_metrics',[])}
                    for h in v.get('history',[]):
                        entry={**meta,**h,**diagnostics.get(h['iteration'],{})}
                        if not is_candidate:
                            entry['stage']='A_B_Q'
                        traces.append(entry)
                    if is_candidate:
                        boundaries.extend({**meta,**r} for r in v.get('checkpoint_metrics',[]) if r.get('stage_boundary'))
                p=root/'logs'/(name+'_cost.json')
                if p.exists():
                    costs.append(dict(meta,**{k:v for k,v in json.loads(p.read_text()).items() if k not in meta}))
            if rep==0:
                v=unit(root,digest,'O_'+k)
                if v:
                    oracle.append(dict(v['meta'],**v['row']))
    frame=pd.DataFrame(records)
    for filename,rows in (('per_run_metrics',records),('support_metrics',support),('edge_gc_metrics',edges),
        ('coverage_diagnostics',coeff),('group_coverage_diagnostics',groups),('fixed_point_trajectory',traces),
        ('stage_release_summary',boundaries),('runtime_summary',costs),('true_state_lgc',oracle)):
        write(rows,root/(filename+'.csv'))
    principal=frame[frame.frozen_comparison].copy() if not frame.empty else pd.DataFrame()
    nonmetric={'network','network_seed','replicate','rho_u','eta','data_seed','input_seed','process_seed','observation_seed','iteration','n_iter','iterations','frozen_comparison','completed','reused'}
    metrics=[k for k in frame.select_dtypes(include=[np.number,bool]).columns if k not in nonmetric] if not frame.empty else []
    cluster=pd.DataFrame(); summary=pd.DataFrame()
    if not principal.empty:
        cluster=principal.groupby(['scope','network_seed','rho_u','method'],as_index=False)[metrics].mean()
        summary=principal.groupby(['scope','rho_u','method'],as_index=False)[metrics].mean()
        counts=principal.groupby(['scope','rho_u','method'],as_index=False).agg(n_runs=('method','size'),n_converged=('converged','sum'))
        summary=summary.merge(counts,on=['scope','rho_u','method'])
    write(cluster,root/'network_cluster_summary.csv'); write(summary,root/'principal_comparison_summary.csv')
    availability=[]
    if not principal.empty:
        for ids,f in principal.groupby(['scope','rho_u','method']):
            availability.append(dict(zip(('scope','rho_u','method'),ids),n_total=len(f),
                n_recorded_LGC=int(f.get('LGC_AUPRC',pd.Series(dtype=float)).notna().sum()),
                status='LGC skipped by user; any recorded values are previous diagnostics only',used_in_gates=False))
    write(availability,root/'lgc_availability.csv')
    for filename,prefixes in [('parameter_recovery_summary',('A_','B_','Theta_','H_u_','active_')),('state_recovery_summary',('state_',)),
        ('q_recovery_summary',('Q_','trace_Q')),('gc_recovery_summary',('GC_','integrated_GC','peak_GC','mean_GC','peak_frequency')),
        ('false_positive_gc_energy',('FP_','ACTIVE_GC_')),('lgc_summary',('LGC_',))]:
        columns=['scope','rho_u','method']+[m for m in metrics if m.startswith(prefixes)]
        write(summary[columns] if not summary.empty else [],root/(filename+'.csv'),columns)
    contrasts=[]; cluster_contrasts=[]
    for source,target,ids in ((principal,contrasts,['scope','network_seed','replicate','rho_u']),
                               (cluster,cluster_contrasts,['scope','network_seed','rho_u'])):
        if source.empty:
            continue
        for identity,f in source.groupby(ids):
            f=f.set_index('method')
            if M0 not in f.index:
                continue
            for method in (M1,M2):
                if method in f.index:
                    target.append(dict(zip(ids,identity),method=method,**{'delta_'+metric:float(f.loc[method,metric])-float(f.loc[M0,metric]) for metric in metrics}))
    write(contrasts,root/'paired_method_contrasts.csv'); write(cluster_contrasts,root/'paired_network_cluster_contrasts.csv')
    complete=not principal.empty and len(principal)==108 and len(principal[principal.method==M2])==36 and all(principal['completed'])
    diagnosis,checks,mechanisms=final_gates(principal,cluster,pd.DataFrame(support),pd.DataFrame(boundaries),complete)
    if status=='TRIAGE_NO_SURVIVOR':
        # A failed safety test may concern B, states or GC rather than null
        # leakage. Do not assign a mechanism from this composite triage gate.
        diagnosis='INCONCLUSIVE'
    if reason:
        diagnosis='INCONCLUSIVE'
    decision=[dict(item='OVERALL_38F_DIAGNOSIS',result=diagnosis,execution_status=status,reason=reason),
        dict(item='SCALE_READY',result=diagnosis=='SPARSE_TEMPERED_GP_SUPPORTED'),
        dict(item='SELECTED_ETA',result=selected),dict(item='TECHNICAL_VALIDITY',result=bool(complete and all(r['technical'] for r in checks)))]
    for r in checks:
        for name,value in r.items():
            if name not in ('scope','rho_u'):
                decision.append(dict(scope=r['scope'],rho_u=r['rho_u'],item=name,result=value))
    write(decision,root/'decision_summary.csv'); write(mechanisms,root/'stage_release_diagnosis.csv')
    atomic_json(dict(overall_diagnosis=diagnosis,complete_evidence=bool(complete),selected_eta=selected,
        conditions=checks,stage_release_diagnoses=mechanisms,scale_ready=diagnosis=='SPARSE_TEMPERED_GP_SUPPORTED'),root/'decision_details.json')
    atomic_json(dict(committed_fits=len(records),required_full_fits=132,committed_true_state_LGC=len(oracle),
        frozen_comparison_rows=len(principal),required_frozen_comparison_rows=108,complete=bool(complete)),root/'progress_status.json')
    report(root,summary,selection,checks,mechanisms,diagnosis,status,reason,complete)
    if plots:
        figures(root,summary,frame,pd.DataFrame(edges),pd.DataFrame(boundaries))
    return diagnosis


def report(root,summary,selection,checks,mechanisms,diagnosis,status,reason,complete):
    lines=['# Experiment 38F',f'Execution: {status}. Diagnosis: {diagnosis}.',
        'The screen is the fixed top-8 IND alpha union top-8 posterior moment rule, without duplicate filling. Candidate kernels and all thresholds are frozen before outcomes.',
        'Stage A fixes baseline B and Q. Stage B releases the TRF coefficients. Stage C releases Q_FIX_010, a provisional covariance stabilizer. The total continuation cap is 1600; stage A/B caps are 300 each.',
        'Self precision remains 1e-4. Theta remains point-estimated; native conditional A covariance is unchanged. No calibrated UQ, p-values or FDR are computed.',
        'Native hard-zero coefficients are point masses: zero truth is covered and missed nonzero truth is not. Their standardized errors are undefined. Selected-group and all-group diagnostics must be interpreted with the saved deterministic-excluded counts.',
        'Spectral GC uses the original production transfer formula and original integral. No screen mask is applied to GC: indirect paths can generate nonzero excluded-edge transfer GC despite exactly zero direct recurrent coefficients.',
        'Protocol revision authorized on 2026-11-07: new LGC computation is skipped, and every LGC convergence/AUPRC gate is removed. Previously calculated values are retained as diagnostics only; missing new values are NA, never zero. LGC does not affect technical validity, kernel selection, confirmation or promotion.',
        'LGC summaries contain only previously recorded values and are incomplete. See lgc_availability.csv for counts; do not interpret partial diagnostic means as a full method comparison. Original results remain under experiment_38f_sparse_tempered_gp_varx; this revision uses the separate _no_lgc directory.',
        'Three observation replicates share a latent trajectory per network/rho. Interpret paired network-cluster means and all-three-network direction checks; no nine-independent-replicate inference is used.',
        'Confirmation is 38F_HELD_OUT_FROM_TUNING_CONFIRMATION, historically characterized but excluded from eta/threshold/support tuning. Development dense-GP references require new fits because 38E covered confirmation networks only.']
    if reason:
        lines.append('Stop reason: '+reason)
    questions=[('Did the screen transfer?',None),('Which eta was selected and why?',None),
        ('Did hard support reduce null leakage?',['A_zero_RMSE']),('Did tempering preserve lag-profile benefits?',['A_active_RMSE','active_lag_shape_error']),
        ('Did B recovery return toward baseline?',['B_RMSE','H_u_NRMSE']),('At which release stage did compensation appear?',None),
        ('Did GC NRMSE improve?',['GC_NRMSE']),('Did GC AUPRC improve or return to baseline?',['GC_AUPRC']),
        ('Did false-positive GC energy decrease?',['FP_GC_MASS_FRACTION']),
        ('What happened to mean, Q95, total and mass fraction of null GC?',['FP_GC_ENERGY_MEAN','FP_GC_ENERGY_Q95','FP_GC_ENERGY_TOTAL','FP_GC_MASS_FRACTION']),
        ('What happened to LGC AUPRC/AUROC?',['LGC_AUPRC','LGC_AUROC']),
        ('Did active/null LGC separation improve?',['LGC_ACTIVE_NULL_MEDIAN_GAP','LGC_null_q95']),
        ('Did LGC and spectral-GC rankings agree?',['LGC_vs_integrated_GC_Spearman']),
        ('What happened to native active-A coverage?',['A_coverage_95_active','z_error_SD_active','A_interval_width_active_mean']),
        ('Is the estimator ready for scale validation?',None),('What exact mechanism remains limiting?',None)]
    for i,(question,metrics) in enumerate(questions,1):
        lines.append(f'\n## {i}. {question}')
        if i in (11,12,13):
            lines.append('Deferred by user instruction. No new LGC is computed and LGC cannot influence advancement; existing diagnostics are retained separately with availability counts.')
            continue
        if not complete:
            lines.append('Final conclusion unassessed until the prescribed gates and full frozen comparison complete.')
        if metrics and not summary.empty:
            cols=['scope','rho_u','method']+[k for k in metrics if k in summary]
            lines.append('```csv\n'+summary[cols].to_csv(index=False).strip()+'\n```')
        elif i==1:
            lines.append('See support_metrics.csv and the support_transfer condition gates: pooled recall >=.95, minimum network recall >=.90. The support rule is never retuned.')
        elif i==2:
            lines.append('Selected eta: '+str(selection.get('eta'))+'. Selection uses six development anchors only, safety and benefit at both rho endpoints, then the specified lexicographic FP-mass/null/AP/GC/active/B/eta order. See kernel_triage_summary.csv.')
        elif i in (6,16):
            lines.append(json.dumps(mechanisms,indent=2) if mechanisms else 'No complete stage comparison is available.')
            if i==16:
                lines.append('Overall limiting diagnosis: '+diagnosis)
        elif i==15:
            lines.append('Ready for a separate frozen-estimator scale-validation experiment.' if diagnosis=='SPARSE_TEMPERED_GP_SUPPORTED' else 'Scale readiness is not established; do not scale inside 38F.')
    lines.append('Final condition gates: '+json.dumps(checks,indent=2))
    (root/'scientific_report.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')


def figures(root,summary,allruns,edges,boundaries):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=root/'plots'; folder.mkdir(exist_ok=True)
    names={'A_active_RMSE':'A_active_RMSE_comparison','A_zero_RMSE':'A_zero_RMSE_comparison','A_self_RMSE':'A_self_RMSE_comparison',
        'B_RMSE':'B_RMSE_comparison','GC_NRMSE':'GC_NRMSE_comparison','GC_AUPRC':'GC_AUPRC_comparison',
        'FP_GC_ENERGY_Q95':'FP_GC_energy_q95_comparison','FP_GC_MASS_FRACTION':'FP_GC_mass_fraction_comparison','LGC_AUPRC':'LGC_AUPRC_comparison'}
    for metric,name in names.items():
        fig,axes=plt.subplots(2,2,figsize=(12,7))
        for ax,(scope,rho) in zip(axes.ravel(),[(s,r) for s in ('DEV','CONF') for r in (0.,.95)]):
            f=summary[(summary.scope==scope)&(summary.rho_u==rho)] if not summary.empty else pd.DataFrame()
            if not f.empty and metric in f and f[metric].notna().any():
                ax.bar(np.arange(len(f)),f[metric]); ax.set_xticks(np.arange(len(f)),f.method.map({M0:'IND',M1:'Dense GP',M2:'Sparse TGP'}))
            if metric.startswith('LGC'):
                ax.text(.5,.95,'LGC deferred; previous partial diagnostics only',transform=ax.transAxes,ha='center',va='top',fontsize=8)
            ax.set_title(f'{scope} rho={rho}'); ax.set_ylabel(metric)
        fig.tight_layout(); fig.savefig(folder/(name+'.png'),dpi=130); plt.close(fig)
    for name,x,y in [('A_active_vs_null_tradeoff','A_zero_RMSE','A_active_RMSE'),('GC_AUPRC_vs_GC_NRMSE','GC_NRMSE','GC_AUPRC'),('FP_GC_mass_vs_GC_AUPRC','FP_GC_MASS_FRACTION','GC_AUPRC')]:
        fig,ax=plt.subplots(figsize=(9,6))
        if not allruns.empty:
            for (scope,rho,method,eta),f in allruns.groupby(['scope','rho_u','method','eta'],dropna=False):
                ax.scatter(f[x].mean(),f[y].mean(),label=f'{scope} rho={rho} {method} eta={eta}')
            ax.legend(fontsize=6,bbox_to_anchor=(1.02,1),loc='upper left')
        ax.set_xlabel(x); ax.set_ylabel(y); fig.tight_layout(); fig.savefig(folder/(name+'.png'),dpi=130); plt.close(fig)
    for name,metric,active_split in [('FP_GC_energy_distribution','integrated_spectral_GC',False),('LGC_active_vs_null_distribution','LGC',True)]:
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for ax,rho in zip(axes,(0.,.95)):
            if not edges.empty:
                f=edges[(edges.rho_u==rho)&edges.frozen_comparison]
                for method,v in f.groupby('method'):
                    if active_split:
                        for active in (False,True):
                            values=v[v.true_active==active][metric].dropna()
                            if len(values):
                                ax.hist(values,bins=35,histtype='step',density=True,label=method+(' active' if active else ' null'))
                    else:
                        values=v[~v.true_active][metric]
                        if len(values):
                            ax.hist(values,bins=35,histtype='step',density=True,label=method)
                ax.legend(fontsize=7)
            ax.set_title(f'rho={rho}; linear scale, zeros retained'); ax.set_xlabel(metric)
        fig.tight_layout(); fig.savefig(folder/(name+'.png'),dpi=130); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    if not boundaries.empty:
        for ax,metric in zip(axes,('A_active_RMSE','B_RMSE','Q_RMSE')):
            for (scope,rho),f in boundaries.groupby(['scope','rho_u']):
                values=f.groupby('stage')[metric].mean().reindex(['A_ONLY','A_B','A_B_Q'])
                ax.plot(values.index,values,label=f'{scope} rho={rho}',marker='o')
            ax.set_ylabel(metric); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(folder/'stage_release_A_B_Q_trajectory.png',dpi=130); plt.close(fig)
