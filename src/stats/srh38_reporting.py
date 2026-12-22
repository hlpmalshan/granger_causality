"""38H evidence joins: immutable references, pooled edge metrics and clusters."""
import json
import numpy as np
import pandas as pd
from src.stats.srh38_support import *
from src.stats.srh38_metrics import populations,summarize_edges
from src.stats.srh38_decision import decide
from src.stats.srh38_workflow import reference_rows
from src.ssm.srh38_priors import tier_names
from src.utils.qshrink38_io import unit,atomic_csv,atomic_json

IDS=['scope','network_seed','replicate','rho_u','method','kappa','initialization']
GROUP=['scope','rho_u','method']


def write(rows,path,columns=None):
    atomic_csv(rows if len(rows) else pd.DataFrame(columns=columns or IDS),path)


def annotate(pop,meta):
    return dict(pop,edges=[dict(meta,**e) for e in pop['edges']],targets=[dict(meta,**e) for e in pop['targets']])


def primary_values(root,digest,scope,selected):
    if not selected:
        return []
    result=[]
    for c in cases(scope):
        value=unit(root,digest,fit_name(*c,selected['kappa']))
        if value is not None:
            result.append(value)
    return result


def save_results(root,cfg,digest,status,reason=None,plots=False):
    selection_path=root/'selected_rescue_strength.json'
    selection=json.loads(selection_path.read_text()) if selection_path.exists() else {}
    winner=selection if selection.get('selected') else None
    runs=[]; edges=[]; targets=[]; coverage=[]; groups=[]; stage=[]; trace=[]; costs=[]; scales=[]; completed=0
    for scope in ('DEV','CONF'):
        for n,r,rho in cases(scope):
            k=key(n,r,rho); du=unit(root,digest,'DATA_'+k)
            if du is None:
                continue
            data=du['data']; core=unit(root,digest,'S_'+k)['support']['retained']
            hard=unit(root,digest,'T_'+k+'_e025'); normalization=unit(root,digest,'R_'+k)
            references=[('B_'+k,BASE,None),('T_'+k+'_e025',HARD,np.inf)]
            fitted=[p.stem for p in sorted((root/'artifacts').glob('F_'+k+'_K*.pkl'))]
            all_results=[(name,label,kappa,unit(root,digest,name)) for name,label,kappa in references]
            all_results += [(name,None,None,unit(root,digest,name)) for name in fitted]
            for name,label,kappa,value in all_results:
                if value is None:
                    continue
                reused=label is not None
                meta=metadata(n,r,rho,label,kappa,'HISTORICAL_REFERENCE') if reused else value['meta']
                initialization=meta['initialization']; primary=initialization!='ZERO_INIT_RESCUE'
                row=dict(value['row'],**meta,completed=bool(value['completed']),primary=primary,reused=reused)
                row['historical_runtime_seconds']=row.get('runtime_seconds',0.) if reused else 0.
                if reused:
                    row['runtime_seconds']=0.
                secondary=unit(root,digest,'L_'+name)
                if secondary:
                    row.update(secondary['row'])
                pop=value.get('populations')
                if reused and normalization is not None:
                    pop=unit(root,digest,'P_'+name,lambda value=value,kappa=kappa,meta=meta:annotate(
                        populations(data,value,hard,core,normalization,cfg,kappa,frozen=unit(root,digest,'EVAL_'+k)),meta))
                if pop:
                    row.update(pop['row'])
                    if primary:
                        edges.extend(pop['edges']); targets.extend(pop['targets'])
                runs.append(row)
                for destination,field in ((coverage,'coverage'),(groups,'group_coverage')):
                    for entry in value.get(field,[]):
                        item=dict(meta,**entry)
                        if 'target' in entry and 'source' in entry:
                            item['prior_tier']=tier_names(core)[entry['target'],entry['source']]
                        destination.append(item)
                if not reused:
                    completed+=int(value['completed'])
                    endpoints={v['iteration']:v for v in value.get('checkpoint_metrics',[])}
                    stage.extend(dict(meta,**{**v,**endpoints.get(v['iteration'],{})}) for v in value.get('stage_endpoints',[]))
                    trace.extend(dict(meta,**v) for v in value.get('history',[]))
                p=root/'logs'/(name+'_cost.json')
                costs.append(dict(meta,**{kk:vv for kk,vv in json.loads(p.read_text()).items() if kk not in meta}) if p.exists() else
                    dict(meta,wall_seconds=0.,CPU_seconds=0.,resource_status='REUSED_HISTORICAL_REFERENCE' if reused else 'COMMITTED_COST_RECORD_PENDING'))
            if normalization:
                tiers=tier_names(core)
                for i in range(len(core)):
                    for j in range(len(core)):
                        scales.append(dict(metadata(n,r,rho,HARD,np.inf,'HISTORICAL_REFERENCE'),target=i,source=j,
                            prior_tier=tiers[i,j],d_ij=float(normalization['d'][i,j]),rescue_precision_scale=float(normalization['d'][i,j]),
                            N_eff=normalization['N_eff'],S_zz_SHA256=normalization['S_zz_SHA256'],Q_anchor_SHA256=normalization['Q_SHA256'],
                            **{'lambda_'+method(k):k*normalization['d'][i,j] if not core[i,j] else np.nan for k in KAPPAS}))
    frame=pd.DataFrame(runs); ef=pd.DataFrame(edges)
    primary=frame[frame.primary] if not frame.empty else frame
    excluded=set(IDS)|{'network','eta','data_seed','input_seed','process_seed','observation_seed','primary','reused','completed'}
    metrics=[c for c in primary.select_dtypes(include=[np.number,bool]).columns if c not in excluded] if not primary.empty else []
    summary=pd.DataFrame(); clusters=pd.DataFrame()
    if not primary.empty:
        summary=primary.groupby(GROUP,as_index=False)[metrics].mean()
        clusters=primary.groupby(['scope','network_seed','rho_u','method'],as_index=False)[metrics].mean()
        counts=primary.groupby(GROUP,as_index=False).agg(n_runs=('method','size'),n_converged=('converged','sum'))
        summary=summary.merge(counts,on=GROUP)
    pooled=[]
    if not ef.empty:
        for keys,level in ((GROUP,'SCOPE_RHO'),(['scope','network_seed','rho_u','method'],'NETWORK_RHO'),
            (['scope','network_seed','replicate','rho_u','method'],'DATASET')):
            for ids,f in ef.groupby(keys):
                ids=ids if isinstance(ids,tuple) else (ids,)
                pooled.append(dict(zip(keys,ids),aggregation_level=level,**summarize_edges(f.to_dict('records'))))
        # Replace unequal/empty per-dataset means with explicit pooled edge
        # metrics. Ordinary A/B/Q/state/overall-GC summaries remain paired means.
        if not summary.empty:
            p=pd.DataFrame([v for v in pooled if v['aggregation_level']=='SCOPE_RHO']).drop(columns='aggregation_level')
            summary=summary.drop(columns=[c for c in p if c in summary and c not in GROUP]).merge(p,on=GROUP,how='left')
        if not clusters.empty:
            keys=['scope','network_seed','rho_u','method']
            p=pd.DataFrame([v for v in pooled if v['aggregation_level']=='NETWORK_RHO']).drop(columns='aggregation_level')
            clusters=clusters.drop(columns=[c for c in p if c in clusters and c not in keys]).merge(p,on=keys,how='left')
    write(runs,root/'per_run_metrics.csv'); write(edges,root/'edge_prior_tier_metrics.csv')
    write(scales,root/'rescue_precision_scales.csv'); write(targets,root/'target_row_compensation_summary.csv')
    write(coverage,root/'coverage_diagnostics.csv'); write(groups,root/'group_coverage_diagnostics.csv')
    write(stage,root/'stage_release_diagnostics.csv'); write(trace,root/'convergence_trace.csv')
    write(costs,root/'runtime_summary.csv'); write(summary,root/'principal_comparison_summary.csv'); write(clusters,root/'network_cluster_summary.csv')
    missed=ef[ef.missed_active_38f] if not ef.empty else []
    null=ef[ef.rescue_null] if not ef.empty else []
    write(missed,root/'missed_active_recovery.csv'); write(null,root/'rescue_null_leakage.csv')
    write(pooled,root/'missed_active_summary.csv'); write(pooled,root/'rescue_null_summary.csv')
    write(pooled,root/'old_fp95_compensation_summary.csv')
    for name,prefixes in [('parameter_recovery_summary',('A_','B_','Theta_','H_u_','active_')),
        ('state_recovery_summary',('state_',)),('q_recovery_summary',('Q_','trace_Q')),
        ('gc_recovery_summary',('GC_','integrated_GC','peak_GC','mean_GC','peak_frequency')),
        ('false_positive_gc_energy',('FP_','ACTIVE_GC_')),('effective_sparsity_summary',('offdiag_group','core_group','rescue_group','fraction_rescue')),
        ('lgc_summary',('LGC_',))]:
        columns=GROUP+[c for c in summary if c not in GROUP and c.startswith(prefixes)]
        write(summary[columns] if not summary.empty else [],root/(name+'.csv'),columns)
    availability=[]
    if not primary.empty:
        for ids,f in primary.groupby(GROUP):
            availability.append(dict(zip(GROUP,ids),n_total=len(f),n_LGC_available=int(f.LGC_AUPRC.notna().sum()) if 'LGC_AUPRC' in f else 0,
                LGC_status='SECONDARY_DIAGNOSTIC_ONLY; isolated post-hoc; never used for kappa or gates'))
    write(availability,root/'lgc_availability.csv')
    paired=[]
    if not primary.empty:
        for ids,f in primary.groupby(['scope','network_seed','replicate','rho_u']):
            h=f[f.method==HARD]
            if len(h)!=1:
                continue
            for _,s in f[f.method.isin(METHODS)].iterrows():
                paired.append(dict(zip(('scope','network_seed','replicate','rho_u'),ids),method=s.method,kappa=s.kappa,
                    **{'delta_'+m:float(s[m])-float(h.iloc[0][m]) for m in metrics if m in s and m in h}))
    write(paired,root/'paired_method_contrasts.csv')
    conf=primary_values(root,digest,'CONF',winner)
    hard_rows=reference_rows(root,digest,cases('CONF')) if len(conf)==18 else []
    decision=decide(root,conf,hard_rows,status,reason)
    decision.update(execution_status=status,reason=reason,selected_kappa=selection.get('kappa'),LGC_used_in_gates=False,
        Q_policy_difference='38H adds full conditional A-row uncertainty; historical 38F references omit it; explicitly user-approved')
    for name in ('triage_decision','development_gate','initialization_sensitivity'):
        p=root/(name+'.json')
        if p.exists():
            decision[name]=json.loads(p.read_text())
    atomic_json(decision,root/'decision_details.json')
    write([dict(item='OVERALL_38H_DIAGNOSIS',result=decision['overall_diagnosis']),
        dict(item='SCALE_READY',result=decision['scale_ready']),dict(item='SELECTED_KAPPA',result=selection.get('kappa')),
        dict(item='COMPENSATION_REALLOCATION_SUPPORTED',result=decision['compensation_supported'])],root/'decision_summary.csv')
    atomic_json(dict(completed_new_fits=completed,required_new_fits_if_all_gates_open=68,
        selected_development_fits=len(primary_values(root,digest,'DEV',winner)),selected_confirmation_fits=len(conf),
        confirmation_opened=(root/'confirmation_opened.json').exists(),complete=bool(status=='COMPLETED' and completed==68 and decision['complete_evidence'])),root/'progress_status.json')
    if not (root/'initialization_sensitivity.csv').exists():
        write([],root/'initialization_sensitivity.csv')
    if not (root/'triage_summary.csv').exists():
        write([],root/'triage_summary.csv')
    from src.stats.srh38_figures import figures,scientific_report
    scientific_report(root,summary,decision,pd.DataFrame(pooled),ef,pd.DataFrame(targets))
    if plots:
        figures(root,summary,ef,pd.DataFrame(targets),selection)
    return decision
