"""Observed-score support evidence, fixed-cardinality transitions and paired outcomes."""
import json
import numpy as np
import pandas as pd
from src.stats.hfdg38_support import *
from src.stats.hfdg38_geometry import signed_svd_inverse
from src.stats.hfdg38_workflow import quality
from src.stats.edge_uq_reporting import correlation
from src.stats.gp_moment_meg_metrics import point_ranking
from src.stats.spgp38_workflow import technically_valid
from src.utils.qshrink38_io import unit,atomic_csv,atomic_json

IDS=['scope','network_seed','replicate','rho_u','method']


def write(rows,path,columns=None):
    atomic_csv(rows if len(rows) else pd.DataFrame(columns=columns or IDS),path)


def final_decision(root,cfg,digest,frame,clusters,status,reason):
    details=[]; complete=bool(len(frame)==108 and len(frame[frame.method==THREE])==36)
    if status in cfg['diagnoses']:
        return status,details,complete
    if reason or not complete:
        return 'INCONCLUSIVE',details,False
    support=json.loads((root/'confirmation_support_gate.json').read_text())
    all_valid=True
    for scope in ('DEV','CONF'):
        for rho in (0.,.95):
            f=frame[(frame.scope==scope)&(frame.rho_u==rho)]
            by={label:v for label,v in f.groupby('method')}
            if not all(label in by and len(by[label])==9 for label in (BASE,TWO,THREE)):
                return 'INCONCLUSIVE',details,False
            b,o,n=[by[label].mean(numeric_only=True) for label in (BASE,TWO,THREE)]
            technical=technically_valid(by[THREE].to_dict('records'),9) and by[THREE].converged.sum()>=8
            c=clusters[(clusters.scope==scope)&(clusters.rho_u==rho)]
            consistent=True; signs={}
            for metric,limit,higher in (('GC_AUPRC',.01,True),('GC_NRMSE',1.03,False)):
                p=c.pivot(index='network_seed',columns='method',values=metric)
                consistent &= len(p)==3 and ((p[THREE]>=p[TWO]-limit).all() if higher else (p[THREE]<=limit*p[TWO]).all())
                signs[metric+'_all_networks_improve']=bool(((p[THREE]-p[TWO])>0).all() if higher else ((p[TWO]-p[THREE])>0).all())
            checks=dict(technical=bool(technical),A_active_preserved=bool(n.A_active_RMSE<=1.05*o.A_active_RMSE),
                A_zero_preserved=bool(n.A_zero_RMSE<=1.05*o.A_zero_RMSE),B_preserved=bool(n.B_RMSE<=1.05*o.B_RMSE),
                state_preserved=bool(n.state_MSE<=1.03*o.state_MSE),GC_AUPRC_preserved=bool(n.GC_AUPRC>=o.GC_AUPRC-.01),
                GC_NRMSE_preserved=bool(n.GC_NRMSE<=1.03*o.GC_NRMSE),FP_Q95_improved=bool(n.FP_GC_ENERGY_Q95<o.FP_GC_ENERGY_Q95),
                FP_mean_preserved=bool(n.FP_GC_ENERGY_MEAN<=1.05*o.FP_GC_ENERGY_MEAN),GC_network_consistency=bool(consistent))
            details.append(dict(scope=scope,rho_u=rho,**checks,passed=all(checks.values()),
                FP_Q95_baseline_strong=bool(n.FP_GC_ENERGY_Q95<=1.10*b.FP_GC_ENERGY_Q95),
                GC_AUPRC_strong=bool(n.GC_AUPRC>o.GC_AUPRC),GC_NRMSE_strong=bool(n.GC_NRMSE<o.GC_NRMSE),**signs))
            all_valid &= technical
    if not all_valid:
        return 'INCONCLUSIVE',details,True
    if not support['passed']:
        tail=all(v['FP_Q95_improved'] for v in details if v['scope']=='CONF')
        if tail and support['pooled_recall_38g']<support['pooled_recall_38f']:
            return 'HFD_REDUCES_FP_TAIL_BUT_LOSES_ACTIVES',details,True
        return 'THREE_SCORE_SUPPORT_DOES_NOT_TRANSFER',details,True
    network=support['network_recall_rows']
    network=pd.DataFrame(network).pivot(index='network_seed',columns='support_method',values='recall')
    recall_consistent=bool((network.THREE_SCORE_FUSED_SUPPORT>=network.TWO_SCORE_38F_SUPPORT).all())
    if all(v['passed'] for v in details) and recall_consistent:
        return 'THREE_SCORE_HFD_SUPPORT_VALIDATED',details,True
    recall_gain=support['pooled_recall_38g']-support['pooled_recall_38f']
    tail_improved=all(v['FP_Q95_improved'] for v in details)
    safe=all(v['A_active_preserved'] and v['A_zero_preserved'] and v['B_preserved'] and v['state_preserved'] and
        v['GC_AUPRC_preserved'] and v['GC_NRMSE_preserved'] for v in details)
    if recall_gain>0 and not tail_improved:
        diagnosis='THREE_SCORE_HFD_SUPPORT_PARTIAL_SUCCESS'
    elif tail_improved and recall_gain<0:
        diagnosis='HFD_REDUCES_FP_TAIL_BUT_LOSES_ACTIVES'
    elif not safe:
        diagnosis='THREE_SCORE_SUPPORT_IMPROVES_SELECTION_BUT_NOT_FINAL_ESTIMATOR'
    else:
        diagnosis='THREE_SCORE_HFD_SUPPORT_PARTIAL_SUCCESS'
    return diagnosis,details,True


def save_results(root,cfg,digest,status,reason=None,plots=False):
    runs=[]; coefficients=[]; native_groups=[]; edges=[]; comparisons=[]; transitions=[]; hfd_ranking=[]; complement=[]; cost=[]; audit=[]; sandwich=[]
    hfd_cases=0; new_fits=0; complete_edges=0
    for scope in ('DEV','CONF'):
        for n,r,rho in cases(scope):
            k=key(n,r,rho); data_unit=unit(root,digest,'DATA_'+k)
            if data_unit is None:
                continue
            data=data_unit['data']; meta=metadata(n,r,rho,THREE)
            old=unit(root,digest,'S_'+k); two=unit(root,digest,'T_'+k+'_e025'); new=unit(root,digest,'F_'+k)
            for name,label in (('B_'+k,BASE),('T_'+k+'_e025',TWO),('F_'+k,THREE)):
                v=unit(root,digest,name)
                if v is None:
                    continue
                row={**v['row'],**metadata(n,r,rho,label),'completed':bool(v['completed'])}
                secondary=unit(root,digest,'L_'+k+'_'+{'B_'+k:'B','T_'+k+'_e025':'T','F_'+k:'F'}[name])
                if secondary is not None:
                    row.update(secondary['row'])
                row['historical_runtime_seconds']=row.get('runtime_seconds',0.) if label!=THREE else 0.
                if label!=THREE:
                    row['runtime_seconds']=0.; row['reused']=True
                runs.append(row)
                coefficients.extend(dict(metadata(n,r,rho,label),**q) for q in v.get('coverage',[]))
                native_groups.extend(dict(metadata(n,r,rho,label),**q) for q in v.get('group_coverage',[]))
                if label==THREE:
                    new_fits+=int(v['completed'])
                p=root/'logs'/(name+'_cost.json')
                cost.append(dict(metadata(n,r,rho,label),**{kk:vv for kk,vv in json.loads(p.read_text()).items() if kk not in meta}) if p.exists() else
                    dict(metadata(n,r,rho,label),wall_seconds=0.,CPU_seconds=0.,resource_status='REUSED_HISTORICAL_REFERENCE'))
            fusion=unit(root,digest,'S3_'+k)
            if fusion is not None:
                comparisons.extend(dict(meta,**q) for q in fusion['comparison']['rows'])
                transitions.append(dict(meta,**fusion['comparison']['transition_summary']))
            pack=unit(root,digest,'H_'+k)
            if pack:
                hfd_cases+=int(pack['completed'])
                audit.extend(dict(meta,**q) for q in pack['audits'])
                p=root/'logs'/('H_'+k+'_cost.json')
                if p.exists():
                    c=json.loads(p.read_text()); cost.append(dict(meta,operation='HFD_SCORE_CONSTRUCTION',**{kk:vv for kk,vv in c.items() if kk not in meta}))
            reference={(e['target'],e['source']):e for e in two['edge_gc']}
            case_edges=[]
            for p in sorted((root/'artifacts').glob(f'E_{k}_??_??.pkl')):
                g=unit(root,digest,p.stem); q=dict(g['row']); i,j=q['target'],q['source']; active=bool(data['mask'][i,j]); complete_edges+=1
                q.update(meta,true_active=active,selected_38f=bool(old['support']['retained'][i,j]),
                    alpha_score=float(old['scores']['scores']['ALPHA'][i,j]),alpha_rank=int(old['scores']['ranks']['ALPHA'][i,j]),
                    moment_score=float(old['scores']['scores']['MOMENT'][i,j]),moment_rank=int(old['scores']['ranks']['MOMENT'][i,j]),
                    true_integrated_GC=reference[i,j]['true_integrated_spectral_GC'],
                    integrated_GC_38f=float(two['gc_energy'][i,j]),FP_GC_energy_38f=float(two['gc_energy'][i,j]) if not active else np.nan,
                    integrated_GC_38g=float(new['gc_energy'][i,j]) if new else np.nan,
                    FP_GC_energy_38g=float(new['gc_energy'][i,j]) if new and not active else np.nan,
                    final_active_lag_RMSE=float(np.sqrt(np.mean((new['A'][:,i,j]-data['A'][:,i,j])**2))) if new and active else np.nan)
                if fusion:
                    q.update(hfd_score=q['HFD_SUPPORT_SCORE'],hfd_rank=int(fusion['ranks']['HFD'][i,j]),
                        HFD_support_rank=int(fusion['ranks']['HFD'][i,j]),three_score_fused=float(fusion['fused'][i,j]),
                        three_score_rank=int(fusion['fused_rank'][i,j]),selected_38g=bool(fusion['support']['retained'][i,j]),
                        transition=fusion['comparison']['transitions'][i,j],FP95_null=bool(fusion['comparison']['fp95'][i,j]))
                else:
                    q.update(hfd_score=q['HFD_SUPPORT_SCORE'],hfd_rank=np.nan,HFD_support_rank=np.nan,three_score_fused=np.nan,
                        three_score_rank=np.nan,selected_38g=np.nan,transition='NOT_EVALUATED',FP95_null=np.nan)
                diag=np.diag(g['V']); widths=3.92*np.sqrt(np.where(diag>=0,diag,np.nan))
                se=np.sqrt(np.where(diag>0,diag,np.nan)); error=g['delta']-data['A'][:,i,j]
                vp,_=signed_svd_inverse(g['V']); z=error/se
                geom=dict(meta,target=i,source=j,true_active=active,HFD_valid=q['HFD_valid'],
                    HFD_sandwich_edge_marginal_width_mean=float(np.nanmean(widths)) if np.isfinite(widths).any() else np.nan,
                    HFD_sandwich_edge_marginal_width_median=float(np.nanmedian(widths)) if np.isfinite(widths).any() else np.nan,
                    HFD_sandwich_group_D2=float(error@vp@error) if q['HFD_valid'] else np.nan,
                    z_error_values=json.dumps(z.tolist()),score_center='EDGE_ZERO_ONE_STEP_HFD_DIAGNOSTIC_CENTER',
                    diagnostic_label='OBSERVED_SCORE_HFD_SUPPORT_DIAGNOSTIC_ONLY; geometric spans are not final confidence intervals')
                geom.update({f'z_lag_{lag+1}':float(value) for lag,value in enumerate(z)})
                sandwich.append(geom); edges.append(q); case_edges.append(q)
            if fusion and len(case_edges)==380:
                f=pd.DataFrame(case_edges); labels=f.true_active.to_numpy(bool)
                rank=point_ranking(labels,-f.HFD_support_rank.to_numpy(),{},'HFD rank; invalid raw scores last, no imputation')
                hfd_ranking.append(dict(meta,HFD_AUPRC=rank['AUPRC'],HFD_AUROC=rank['ROC_AUC'],
                    HFD_TPR_at_FPR_0p05=rank['TPR_at_empirical_FPR_le_0p05'],HFD_Precision_at_FPR_0p05=rank['precision_at_empirical_FPR_le_0p05'],
                    HFD_vs_alpha_Spearman=correlation(f.HFD_SUPPORT_SCORE,f.alpha_score,True),
                    HFD_vs_moment_Spearman=correlation(f.HFD_SUPPORT_SCORE,f.moment_score,True),
                    HFD_vs_integrated_GC_Spearman=correlation(f.HFD_SUPPORT_SCORE,f.integrated_GC_38f,True)))
                bits=(f.alpha_rank<=8).astype(int)*4+(f.moment_rank<=8).astype(int)*2+(f.HFD_support_rank<=8).astype(int)
                names={4:'top8_alpha_only',2:'top8_moment_only',1:'top8_hfd_only',6:'top8_alpha_and_moment',5:'top8_alpha_and_hfd',3:'top8_moment_and_hfd',7:'top8_all_three',0:'top8_none'}
                for active in (True,False):
                    subset=f.true_active==active
                    for code,label in names.items():
                        complement.append(dict(meta,true_active=active,combination=label,count=int(((bits==code)&subset).sum()),
                            proportion=float(((bits==code)&subset).sum()/subset.sum())))
    frame=pd.DataFrame(runs); edge_frame=pd.DataFrame(edges)
    sandwich_summary=[]
    if sandwich:
        for ids,f in pd.DataFrame(sandwich).groupby(['scope','rho_u','true_active']):
            z=f[[f'z_lag_{lag+1}' for lag in range(5)]].to_numpy(float).ravel()
            z=z[np.isfinite(z)]; label='active' if ids[2] else 'null'
            sandwich_summary.append(dict(scope=ids[0],rho_u=ids[1],true_active=ids[2],n_edge_groups=len(f),
                **{'HFD_sandwich_'+label+'_zSD':float(np.std(z,ddof=1)) if len(z)>1 else np.nan,
                   'HFD_sandwich_'+label+'_group_D2':float(f.HFD_sandwich_group_D2.mean())},
                HFD_sandwich_edge_marginal_width_mean=float(f.HFD_sandwich_edge_marginal_width_mean.mean()),
                diagnostic_label='OBSERVED_SCORE_HFD_SUPPORT_DIAGNOSTIC_ONLY'))
    write(sandwich_summary,root/'hfd_sandwich_summary.csv')
    for filename,rows in (('per_run_metrics',runs),('coverage_diagnostics',coefficients),('group_coverage_diagnostics',native_groups),
        ('edge_hfd_scores',edges),('edge_support_score_geometry',edges),('three_score_rankings',edges),('support_comparison',comparisons),
        ('support_transition_per_case',transitions),('hfd_numerical_validation',audit),('hfd_sandwich_diagnostics',sandwich),
        ('hfd_score_ranking_metrics',hfd_ranking),('score_complementarity',complement),('runtime_summary',cost)):
        write(rows,root/(filename+'.csv'))
    transitions_summary=[]
    if comparisons:
        comp=pd.DataFrame(comparisons)
        grouped=comp.groupby(['scope','network_seed','rho_u','support_method'])[['active_retained','active_total','selected_offdiag']].sum()
        for ids,t in pd.DataFrame(transitions).groupby(['scope','network_seed','rho_u']):
            old,new=[grouped.loc[(*ids,name)] for name in ('TWO_SCORE_38F_SUPPORT','THREE_SCORE_FUSED_SUPPORT')]
            d=dict(zip(('scope','network_seed','rho_u'),ids))
            labels=('KEEP_ACTIVE','KEEP_NULL','RESCUE_ACTIVE','RESCUE_NULL','DEMOTE_ACTIVE','DEMOTE_NULL','EXCLUDE_ACTIVE','EXCLUDE_NULL')
            d.update({label:int(t[label].sum()) for label in labels})
            d.update({label+'_38f_GC_energy':float(t[label+'_38f_GC_energy'].sum()) for label in labels})
            d.update(support_recall_38f=float(old.active_retained/old.active_total),support_recall_38g=float(new.active_retained/new.active_total),
                support_precision_38f=float(old.active_retained/old.selected_offdiag),support_precision_38g=float(new.active_retained/new.selected_offdiag),
                FP95_demotion_rate=float(t.FP95_null_demoted_count.sum()/t.FP95_null_count.sum()) if t.FP95_null_count.sum() else np.nan,
                missed_active_rescue_rate=float(t.n_rescued_active.sum()/t.n_missed_active_38f.sum()) if t.n_missed_active_38f.sum() else np.nan)
            transitions_summary.append(d)
    write(transitions_summary,root/'support_transition_summary.csv')
    if not edge_frame.empty:
        write(edge_frame[edge_frame.transition.isin(['RESCUE_ACTIVE','EXCLUDE_ACTIVE'])],root/'missed_active_rescue_summary.csv')
        write(edge_frame[(~edge_frame.true_active)&edge_frame.selected_38f],root/'fp95_demotion_summary.csv')
    else:
        write([],root/'missed_active_rescue_summary.csv'); write([],root/'fp95_demotion_summary.csv')
    metrics=[]; clusters=pd.DataFrame(); summary=pd.DataFrame()
    if not frame.empty:
        metrics=[c for c in frame.select_dtypes(include=[np.number,bool]).columns if c not in ('network','network_seed','replicate','rho_u','eta','data_seed','input_seed','process_seed','observation_seed','iteration','n_iter','iterations')]
        clusters=frame.groupby(['scope','network_seed','rho_u','method'],as_index=False)[metrics].mean()
        summary=frame.groupby(['scope','rho_u','method'],as_index=False)[metrics].mean()
        counts=frame.groupby(['scope','rho_u','method'],as_index=False).agg(n_runs=('method','size'),n_converged=('converged','sum'))
        summary=summary.merge(counts,on=['scope','rho_u','method'])
    write(clusters,root/'network_cluster_summary.csv'); write(summary,root/'principal_comparison_summary.csv')
    for filename,prefixes in [('parameter_recovery_summary',('A_','B_','Theta_','H_u_','active_')),('state_recovery_summary',('state_',)),
        ('q_recovery_summary',('Q_','trace_Q')),('gc_recovery_summary',('GC_','integrated_GC','peak_GC','mean_GC','peak_frequency')),
        ('false_positive_gc_energy',('FP_','ACTIVE_GC_')),('lgc_summary',('LGC_',))]:
        columns=['scope','rho_u','method']+[m for m in metrics if m.startswith(prefixes)]
        write(summary[columns] if not summary.empty else [],root/(filename+'.csv'),columns)
    availability=[]
    if not frame.empty:
        for ids,f in frame.groupby(['scope','rho_u','method']):
            availability.append(dict(zip(('scope','rho_u','method'),ids),n_total=len(f),n_LGC_available=int(f.LGC_AUPRC.notna().sum()) if 'LGC_AUPRC' in f else 0,
                status='SECONDARY_DIAGNOSTIC_ONLY; isolated post-hoc computation; no LGC gate'))
    write(availability,root/'lgc_availability.csv')
    paired=[]
    if not frame.empty:
        for ids,f in frame.groupby(['scope','network_seed','replicate','rho_u']):
            f=f.set_index('method')
            if TWO in f.index and THREE in f.index:
                paired.append(dict(zip(('scope','network_seed','replicate','rho_u'),ids),**{'delta_'+m:float(f.loc[THREE,m])-float(f.loc[TWO,m]) for m in metrics}))
    write(paired,root/'paired_method_contrasts.csv')
    diagnosis,conditions,complete=final_decision(root,cfg,digest,frame,clusters,status,reason)
    gates={name:json.loads((root/(name+'.json')).read_text()) for name in ('phase_1_technical','phase_1_incremental_gate','development_support_gate',
        'development_fit_gate','confirmation_support_gate') if (root/(name+'.json')).exists()}
    decision=dict(overall_diagnosis=diagnosis,execution_status=status,reason=reason,complete_evidence=complete,
        phase_gates=gates,conditions=conditions,scale_ready=diagnosis=='THREE_SCORE_HFD_SUPPORT_VALIDATED',LGC_used_in_gates=False)
    atomic_json(decision,root/'decision_details.json')
    write([dict(item='OVERALL_38G_DIAGNOSIS',result=diagnosis),dict(item='SCALE_READY',result=decision['scale_ready'])]+
        [dict(scope=c['scope'],rho_u=c['rho_u'],item=k,result=v) for c in conditions for k,v in c.items() if k not in ('scope','rho_u')],root/'decision_summary.csv')
    atomic_json(dict(completed_HFD_cases=hfd_cases,completed_HFD_edges=complete_edges,required_edges_if_all_gates_open=13680,
        completed_new_fits=new_fits,required_new_fits_if_all_gates_open=36,complete=complete),root/'progress_status.json')
    report(root,summary,decision,hfd_ranking,transitions_summary,edge_frame)
    if plots:
        figures(root,summary,edge_frame,pd.DataFrame(comparisons))
    return diagnosis


def report(root,summary,decision,ranking,transitions,edges):
    lines=['# Experiment 38G',f"Execution: {decision['execution_status']}. Primary diagnosis: {decision['overall_diagnosis']}.",
        'The sole estimator change is support ranking. Eta=.25, q20 TRF, self precision 1e-4, Q_FIX010, baseline initialization and staged continuation remain frozen.',
        'HFD is OBSERVED_LIKELIHOOD_SUPPORT_EVIDENCE, not ESTIMATOR_ALIGNED_FINAL_SCORE. Temporal scores are canonical innovations finite differences. HFD bread differentiates the matching Fisher-identity observed total score with a newly recomputed Kalman/RTS posterior at every perturbation. It is not a frozen-posterior complete-data or conditional-regression gradient.',
        'All parameters except the five deleted edge coefficients are fixed at the 38F TGP anchor. Observed q20 prehistory is preserved by an exact four-feature deterministic-drive conversion. The qualified block backend must agree with the canonical historical filter/RTS before production.',
        'The original uncentered Bartlett/Newey-West HAC at bandwidth 10 is reused. H is mean-scaled, J is the original SUM meat divided by T, and V=H+ J H+T/T. The signed SVD keeps singular ratios >=1e-10, including indefinite bread. No scientific ridge, positive eigenvalue floor, test threshold, p-value or FDR is used.',
        'The native posterior covariance remains separate and is only NATIVE_POSTERIOR_DIAGNOSTIC_ONLY. Sandwich widths are descriptive Gaussian-reference geometric spans (3.92 SD), not final confidence intervals. Sandwich z and D2 use the edge-zero one-step effect as their diagnostic center.',
        'Every target has exactly its historical 38F number of off-diagonal candidates. Invalid raw HFD scores remain NA and rank last with source-index ties; they are never silently replaced by zero.',
        'All main comparisons use END_TO_END production transfer GC, retaining indirect-path contributions on hard-excluded edges. AONLY is recorded separately. Three observation replicates share trajectories; use pooled counts and three network clusters rather than nine-independent-network inference.',
        'Confirmation HFD geometry is unopened until all four required development gates pass. The preferred confirmation minimum-network recall .90 is reported, not added as an unstated hard gate. Network recall must not decline; GC preservation tolerances apply per network/rho, with raw improvement signs also reported.',
        'LGC is secondary and runs separately after the main scientific outputs have been committed. Historical or completed secondary values are retained; all missing values are NA. No LGC value or convergence flag blocks this experiment.']
    questions=[('Was the canonical implementation valid?',None),('How complementary was HFD?',None),
        ('Were missed active edges ranked highly?',None),('What fraction of missed actives were rescued?',None),
        ('Were rescued actives meaningful in true GC?',None),('Were retained null edges demoted?',None),
        ('What fraction of the FP95 tail was excluded?',None),('Did pooled recall improve at fixed cardinality?',None),
        ('Did minimum-network recall improve?',None),('Did support precision improve?',None),
        ('Was active-A recovery preserved?',['A_active_RMSE']),('Was zero-A recovery controlled?',['A_zero_RMSE']),
        ('Did B, Q and state recovery remain healthy?',['B_RMSE','Q_RMSE','state_MSE']),
        ('Was GC NRMSE preserved?',['GC_NRMSE']),('Was GC AUPRC preserved?',['GC_AUPRC']),
        ('Did FP-GC Q95 improve?',['FP_GC_ENERGY_Q95','FP_GC_ENERGY_MEAN']),('What happened to LGC?',None),
        ('What does sandwich geometry suggest for future UQ?',None),('Is three-score support validated?',None),
        ('Is scale validation justified?',None),('Is hard support still limiting?',None)]
    for i,(question,metrics) in enumerate(questions,1):
        lines.append(f'\n## {i}. {question}')
        if metrics and not summary.empty:
            columns=['scope','rho_u','method']+[m for m in metrics if m in summary]
            lines.append('```csv\n'+summary[columns].to_csv(index=False).strip()+'\n```')
        elif i==1:
            p=root/'implementation_validation.json'; lines.append(p.read_text() if p.exists() else 'Implementation gate is not yet complete.')
        elif i==2:
            lines.append(pd.DataFrame(ranking).to_csv(index=False) if ranking else 'Not yet assessed; see score_complementarity.csv and hfd_score_ranking_metrics.csv.')
        elif i in (3,4,5,6,7,8,9,10):
            if edges.empty or not edges.selected_38g.notna().any():
                lines.append('Not yet assessed; complete HFD case geometry and frozen fusion are required.')
            elif i in (3,5,6):
                evaluated=edges[edges.selected_38g.notna()]
                missed=evaluated[evaluated.true_active&~evaluated.selected_38f]
                rescued=evaluated[evaluated.transition=='RESCUE_ACTIVE']
                demoted=evaluated[evaluated.transition=='DEMOTE_NULL']
                if i==3:
                    lines.append(f'{len(missed)} missed-active edges evaluated; median HFD rank {missed.HFD_support_rank.median():.4g}. Rank 1 is strongest. See missed_active_rescue_summary.csv.')
                elif i==5:
                    lines.append(f'{len(rescued)} rescued active edges; median true integrated GC {rescued.true_integrated_GC.median():.4g}; total {rescued.true_integrated_GC.sum():.4g}. These are descriptive results, without a new magnitude threshold.')
                else:
                    lines.append(f'{len(demoted)} retained null edges demoted; their summed 38F GC energy is {demoted.FP_GC_energy_38f.sum():.4g}.')
            else:
                lines.append('```csv\n'+pd.DataFrame(transitions).to_csv(index=False).strip()+'\n```')
                lines.append('Pooled recall, precision and minimum-network recall are recorded in the phase gates below. FP95 exclusion includes already-excluded tail edges; DEMOTE_NULL separately counts retained-to-excluded transitions.')
        elif i==17:
            lines.append('SECONDARY_DIAGNOSTIC_ONLY. See lgc_summary.csv, lgc_availability.csv and posthoc_lgc_status.json. Missing results are NA; secondary failures leave the main diagnosis unchanged.')
        elif i==18:
            lines.append('See hfd_sandwich_diagnostics.csv. Rank/conditioning and diagnostic widths/z/D2 describe local edge-deletion geometry; they do not establish estimator-aligned or calibrated final uncertainty.')
        elif i==19:
            lines.append(decision['overall_diagnosis'])
        elif i==20:
            lines.append('Eligible only for a separate frozen-estimator scale study.' if decision['scale_ready'] else 'Scale readiness is not established; do not scale inside 38G.')
        else:
            lines.append('A failed fixed-cardinality support gate motivates a separate soft/tiered-support study; no weights, budgets or priors are retuned here. Later outcomes remain unassessed when a gate closes.')
    lines.append('\n## Phase gates\n\n'+json.dumps(decision['phase_gates'],indent=2))
    lines.append('\n## Final paired conditions\n\n'+json.dumps(decision['conditions'],indent=2))
    (root/'scientific_report.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')


def figures(root,summary,edges,comparison):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=root/'plots'; folder.mkdir(exist_ok=True)
    def scatter(name,x,y,mask=None,highlight=None):
        fig,ax=plt.subplots(figsize=(7,5)); f=edges if mask is None or edges.empty else edges[mask]
        if not f.empty and x in f and y in f:
            ax.scatter(f[x],f[y],s=7,alpha=.35)
            if highlight is not None:
                h=f[highlight.reindex(f.index).fillna(False)]; ax.scatter(h[x],h[y],s=20,facecolors='none',edgecolors='red',label='38F null Q95 tail'); ax.legend()
        ax.set_xlabel(x); ax.set_ylabel(y); fig.tight_layout(); fig.savefig(folder/(name+'.png'),dpi=130); plt.close(fig)
    for name,x,y in [('alpha_vs_moment_score','alpha_score','moment_score'),('alpha_vs_hfd_score','alpha_score','hfd_score'),('moment_vs_hfd_score','moment_score','hfd_score')]:
        scatter(name,x,y)
    for name,column in [('three_score_active_null_distribution','three_score_fused'),('hfd_condition_number_distribution','HFD_condition_number'),('hfd_effective_rank_distribution','HFD_effective_rank')]:
        fig,ax=plt.subplots(figsize=(7,5))
        if not edges.empty:
            for active,f in edges.groupby('true_active'):
                values=f[column].to_numpy(float); values=values[np.isfinite(values)]
                if len(values):
                    ax.hist(values,bins=35,histtype='step',label='active' if active else 'null')
            if ax.get_legend_handles_labels()[0]:
                ax.legend()
        ax.set_xlabel(column); fig.tight_layout(); fig.savefig(folder/(name+'.png'),dpi=130); plt.close(fig)
    for name,metric in [('support_recall_38f_vs_38g','support_active_recall'),('support_precision_38f_vs_38g','support_precision')]:
        fig,ax=plt.subplots(figsize=(7,5))
        if not comparison.empty:
            f=comparison.groupby('support_method')[['active_retained','active_total','selected_offdiag']].sum()
            values=f.active_retained/(f.active_total if metric=='support_active_recall' else f.selected_offdiag)
            ax.bar(['38F','38G'],values.reindex(['TWO_SCORE_38F_SUPPORT','THREE_SCORE_FUSED_SUPPORT'])); ax.set_ylim(0,1)
        ax.set_ylabel(metric); fig.tight_layout(); fig.savefig(folder/(name+'.png'),dpi=130); plt.close(fig)
    if edges.empty:
        active=null=highlight=None
    else:
        active=edges.true_active&~edges.selected_38f; null=~edges.true_active&edges.selected_38f; highlight=edges.FP95_null.fillna(False).astype(bool)
    scatter('missed_active_hfd_rank','HFD_support_rank','true_integrated_GC',active)
    scatter('fp95_null_hfd_rank','HFD_support_rank','FP_GC_energy_38f',null,highlight)
    for name,metric in [('FP_GC_Q95_38f_vs_38g','FP_GC_ENERGY_Q95'),('FP_GC_mass_38f_vs_38g','FP_GC_MASS_FRACTION'),
        ('GC_AUPRC_38f_vs_38g','GC_AUPRC'),('GC_NRMSE_38f_vs_38g','GC_NRMSE'),
        ('A_active_RMSE_38f_vs_38g','A_active_RMSE'),('A_zero_RMSE_38f_vs_38g','A_zero_RMSE')]:
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for ax,rho in zip(axes,(0.,.95)):
            if not summary.empty:
                f=summary[(summary.rho_u==rho)&summary.method.isin([TWO,THREE])]
                for scope,g in f.groupby('scope'):
                    g=g.set_index('method'); values=[g.loc[m,metric] if m in g.index else np.nan for m in (TWO,THREE)]
                    ax.plot(['38F','38G'],values,marker='o',label=scope)
                if ax.get_legend_handles_labels()[0]:
                    ax.legend()
            ax.set_title(f'rho={rho}'); ax.set_ylabel(metric)
        fig.tight_layout(); fig.savefig(folder/(name+'.png'),dpi=130); plt.close(fig)
