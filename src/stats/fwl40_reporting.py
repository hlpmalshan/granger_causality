"""Paired prospective gates and descriptive retrospective mechanism reports."""
import re
import json
from itertools import combinations
import numpy as np
from src.stats.fwl40_support import ARMS,name,unit,atomic_csv,atomic_json

METRICS=('A_AUPRC','GC_AUPRC','RelErr_A','state_NMSE','test_likelihood','test_whiteness','rho_canonical','R_excitation',
         'effective_rank_Szz_perp','condition_number_Szz_perp')

def median(rows,key):
    return float(np.median([r[key] for r in rows])) if rows else None

def metric_delta(a,b):
    return dict(A_AUPRC_gain=b['A_AUPRC']-a['A_AUPRC'],GC_AUPRC_gain=b['GC_AUPRC']-a['GC_AUPRC'],
        A_relative_reduction=(a['RelErr_A']-b['RelErr_A'])/max(a['RelErr_A'],1e-30),
        NMSE_relative_increase=(b['state_NMSE']-a['state_NMSE'])/max(a['state_NMSE'],1e-30))

def compare(rows,cfg,status):
    summaries=[]; gates={}
    for rho in (0.,.95):
        table={}
        for arm in ARMS:
            for readout in ('VAL','FINAL'):
                selected=[r for r in rows if r['rho']==rho and r['arm']==arm and r['readout']==readout]
                summary=dict(rho=rho,arm=arm,readout=readout,n=len(selected),**{k:median(selected,k) for k in METRICS})
                summaries.append(summary)
                table[arm,readout]=summary
        if any(r['n']!=9 for r in table.values()):
            continue
        c,f,o=[table[a,'VAL'] for a in ARMS]
        delta=metric_delta(c,f);oracle=metric_delta(c,o)
        final={(r['seed'],r['start']):r for r in rows if r['rho']==rho and r['arm']=='FWL' and r['readout']=='FINAL'}
        selected=[r for r in rows if r['rho']==rho and r['arm']=='FWL' and r['readout']=='VAL']
        margins=[r['test_likelihood']-final[r['seed'],r['start']]['test_likelihood']+
                 final[r['seed'],r['start']]['likelihood_se'] for r in selected]
        stable=all(r['spectral_radius']<.995 for r in rows if r['rho']==rho and r['arm'] in ('C','FWL'))
        gates[str(rho)]=dict(**delta,oracle=oracle,stable=stable,heldout_margin=float(np.median(margins)),
            test_generalization=bool(np.median(margins)>=0),
            rho_canonical=f['rho_canonical'],R_excitation=f['R_excitation'],
            effective_rank_Szz_perp=f['effective_rank_Szz_perp'],condition_number_Szz_perp=f['condition_number_Szz_perp'])
    label='UNASSESSED'
    if status=='COMPLETED' and len(gates)==2:
        control,primary=gates['0.0'],gates['0.95']
        regression=(control['A_AUPRC_gain']<=-.02 or control['GC_AUPRC_gain']<=-.02 or
            control['A_relative_reduction']<=-.05 or control['NMSE_relative_increase']>=.05)
        gain=(primary['A_AUPRC_gain']>=.02 and primary['GC_AUPRC_gain']>=.02 and primary['A_relative_reduction']>=.10)
        d=cfg['diagnostic_thresholds']
        limited=(primary['rho_canonical']>=d['near_one'] and primary['R_excitation']<=d['small_excitation'] and
            (primary['effective_rank_Szz_perp']<=100*d['low_entropy_rank_fraction'] or primary['condition_number_Szz_perp']>=d['bad_condition']))
        oracle_material=(min(primary['oracle']['A_AUPRC_gain'],primary['oracle']['GC_AUPRC_gain'])>=d['material_oracle_AP'] or
            primary['oracle']['A_relative_reduction']>=d['material_oracle_coefficient'])
        if regression:label='CONTROL_REGRESSION'
        elif gain and primary['NMSE_relative_increase']<=cfg['state_tolerance'] and all(g['stable'] and g['test_generalization'] for g in gates.values()):
            label='FWL_SEPARATION_SUCCESS'
        elif primary['A_relative_reduction']>=.10 and not gain:label='COEFFICIENT_ONLY_IMPROVEMENT'
        elif not gain and limited:label='INFORMATION_LIMITED_PERSISTENT_INPUT'
        elif not gain and oracle_material and primary['R_excitation']>d['small_excitation']:label='ORTHOGONALIZATION_INSUFFICIENT'
        elif not gain and not oracle_material:label='EXOGENOUS_ESTIMATION_NOT_PRIMARY'
        else:label='INCONCLUSIVE'
    return summaries,dict(primary_diagnosis=label,prospective_gates=gates,execution_status=status)

def corr(x,y):
    return float(np.corrcoef(x,y)[0,1]) if len(x)>1 and np.ptp(x)>0 and np.ptp(y)>0 else None

def save(root,cfg,digest,status,error=None):
    pattern=r'(?:RET|CONF)_\d+_r\d+_(?:C|FWL|TRUEB)_s\d+'
    def read(path):return unit(root,digest,path.stem)
    paths=sorted((root/'artifacts').glob('*.pkl'))
    fits=[read(p) for p in paths if re.fullmatch(pattern,p.stem)]
    evaluations=[read(p) for p in paths if re.fullmatch('EVAL_'+pattern,p.stem)]
    geometry=[]
    for fit in fits:
        item=fit['item'];run=name(item)
        for s in fit['summaries']:
            cp=unit(root,digest,f"{run}_S{s['sweep']:04d}")
            geometry.append(dict(item,run=run,**s,**cp['geometry'],selected=s['sweep']==fit['selected']['sweep']))
    all_rows=[];regrets=[];conflicts=[];groups={};trajectory=[]
    for ev in evaluations:
        item=ev['item'];points=ev['points'];trajectory.extend(points)
        for label,value in ev['readouts'].items():
            groups.setdefault((item['scope'],item['seed'],item['rho'],item['arm'],label),[]).append(value)
            all_rows.append(dict(value['row'],readout=label))
        selected=ev['readouts']['VAL']['row']
        regret=dict(item,selected_sweep=selected['sweep'])
        for field,fn in [('A_AUPRC',max),('GC_AUPRC',max),('RelErr_A',min)]:
            point=fn(points,key=lambda p:p[field])
            regret.update({field+'_oracle_sweep':point['sweep'],field+'_regret':abs(point[field]-selected[field])})
        regrets.append(regret)
        conflict=dict(item)
        for key in ('observed_loglik','likelihood_mean','test_likelihood'):
            if key not in points[0]:continue
            ll=[p[key] for p in points]
            for field,sign in [('RelErr_A',1),('GC_AUPRC',-1)]:
                val=[p[field] for p in points]
                conflict[key+'_'+field+'_corr']=corr(ll,val)
                conflict[key+'_'+field+'_conflict']=any(b>a and sign*(v-u)>0 for a,b,u,v in zip(ll,ll[1:],val,val[1:]))
        conflict['LIKELIHOOD_RECOVERY_CONFLICT']=any(v for k,v in conflict.items() if k.endswith('_conflict'))
        conflicts.append(conflict)
    sensitivity=[]
    for values in groups.values():
        for u,v in combinations(sorted(values,key=lambda x:x['row']['start']),2):
            a,b=u['param']['A'],v['param']['A'];s,t=u['top_K_support'],v['top_K_support']
            row={k:u['row'][k] for k in ('scope','seed','rho','arm')}
            label=next(k[-1] for k,val in groups.items() if val is values)
            sensitivity.append(dict(row,readout=label,start_a=u['row']['start'],start_b=v['row']['start'],
                D_A=float(np.linalg.norm(a-b)/(1+np.linalg.norm(a))),support_Jaccard=float(1-(s&t).sum()/max(1,(s|t).sum())),
                absolute_likelihood_difference=abs(u['row']['observed_loglik']-v['row']['observed_loglik']),
                GC_distance=float(np.linalg.norm(u['spectra']-v['spectra'])/(1+np.linalg.norm(u['spectra'])))))
    retrospective=[r for r in all_rows if r['scope']=='RET'];prospective=[r for r in all_rows if r['scope']=='CONF']
    paired={}
    for row in all_rows:
        paired.setdefault((row['scope'],row['seed'],row['rho'],row['start'],row['readout']),{})[row['arm']]=row
    gaps=[]
    for (scope,seed,rho,start,readout),values in paired.items():
        if len(values)!=3:continue
        for metric,sign in [('A_AUPRC',1),('GC_AUPRC',1),('RelErr_A',-1)]:
            c,f,t=[values[a][metric] for a in ARMS]
            gaps.append(dict(scope=scope,seed=seed,rho=rho,start=start,readout=readout,metric=metric,C=c,FWL=f,TRUEB=t,
                oracle_improves=sign*(t-c)>0,gap_closed=(f-c)/(t-c) if sign*(t-c)>0 else None))
    comparisons,decision=compare(prospective,cfg,status)
    decision.update(completed_fits=len(fits),evaluated_fits=len(evaluations),reason=error)
    selected_geom=[g for g in geometry if g['selected']]
    summary=[]
    for scope,rho,arm in sorted({(g['scope'],g['rho'],g['arm']) for g in selected_geom}):
        rows=[g for g in selected_geom if (g['scope'],g['rho'],g['arm'])==(scope,rho,arm)]
        summary.append(dict(scope=scope,rho=rho,arm=arm,n=len(rows),**{k:median(rows,k) for k in METRICS[6:]}))
    manifest=[t['manifest'] for p in paths if p.stem.startswith('TRIAL_') for t in read(p)]
    networks=unit(root,digest,'NETWORKS')
    if networks:
        atomic_csv(networks['rejections'],root/'network_seed_rejections.csv')
    runtime=[]
    for f in fits:
        meta=f['item'];path=root/'logs'/f'{name(meta)}_inner_solves.jsonl'
        count=maximum=iterations=0;pg=0.
        if path.exists():
            for line in path.open(encoding='utf8'):
                try:r=json.loads(line)
                except json.JSONDecodeError:continue
                count+=1;iterations+=r['iterations'];maximum=max(maximum,r['iterations']);pg=max(pg,r['pg_residual'] or 0)
        runtime.append(dict(meta,**f['runtime'],inner_solves=count,total_inner_iterations=iterations,max_inner_iterations=maximum,max_PG_residual=pg))
    tables=dict(dataset_manifest=manifest,confounding_geometry=geometry,canonical_correlation_summary=summary,residual_excitation_summary=summary,
        retrospective_mechanism_metrics=retrospective,confirmation_run_metrics=prospective,method_comparison=comparisons,oracle_gap_closed=gaps,
        validation_oracle_regret=regrets,initialization_sensitivity=sensitivity,likelihood_recovery_conflict=conflicts,runtime_summary=runtime,decision_summary=[decision],
        checkpoint_recovery_metrics=trajectory)
    for key,rows in tables.items():
        atomic_csv(rows,root/(key+'.csv'))
    atomic_json(decision,root/'decision_details.json')
    lines=['# Experiment 40D',f"Primary diagnosis is {decision['primary_diagnosis']}.",
        'Retrospective trials are descriptive. The primary decision uses new prospective systems at both persistences. TRUEB inherits the paired C checkpoint and sweep budget.',
        'The generalization gate compares FWL-VAL against FWL-FINAL within the final validation standard error, as in 40C.',
        'Oracle-gap fractions are reported only where TRUEB improves. Effective rank is the exponentiated entropy of normalized positive eigenvalues.',
        *[f"rho {rho} {result}" for rho,result in decision['prospective_gates'].items()]]
    (root/'scientific_report.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')
    figures(root,selected_geom,all_rows,regrets)
    return decision

def figures(root,geometry,rows,regrets):
    from src.utils.fwl40_environment import configure
    configure()
    import matplotlib.pyplot as plt
    def scatter(filename,xlabel,ylabel,points):
        fig,ax=plt.subplots()
        for arm,x,y in points:
            ax.scatter(x,y,label=arm,s=15,alpha=.6)
        if points:ax.legend()
        ax.set(xlabel=xlabel,ylabel=ylabel);fig.tight_layout()
        fig.savefig(root/'plots'/(filename+'.png'),dpi=140);plt.close(fig)
    val=[r for r in rows if r['readout']=='VAL']
    for filename,field,data in [('canonical_correlation_vs_rho','rho_canonical',geometry),('residual_excitation_vs_rho','R_excitation',geometry),
                                ('A_AUPRC_vs_rho','A_AUPRC',val),('GC_AUPRC_vs_rho','GC_AUPRC',val)]:
        scatter(filename,'Input persistence',field,[(a,[r['rho'] for r in data if r['arm']==a],[r[field] for r in data if r['arm']==a]) for a in ARMS if data])
    def paired(left,right,field):
        a={(r['seed'],r['rho'],r['start']):r[field] for r in val if r['arm']==left and r['scope']=='CONF'}
        b={(r['seed'],r['rho'],r['start']):r[field] for r in val if r['arm']==right and r['scope']=='CONF'}
        k=sorted(a.keys()&b.keys());return [('Prospective',[a[i] for i in k],[b[i] for i in k])] if k else []
    for field in ('A_AUPRC','GC_AUPRC','RelErr_A'):
        scatter('C_vs_FWL_'+field,'C '+field,'FWL '+field,paired('C','FWL',field))
    scatter('FWL_vs_TRUEB','FWL GC AUPRC','TRUEB GC AUPRC',paired('FWL','TRUEB','GC_AUPRC'))
    scatter('selected_vs_oracle_sweep','Validation sweep','GC oracle sweep',
        [(a,[r['selected_sweep'] for r in regrets if r['arm']==a],[r['GC_AUPRC_oracle_sweep'] for r in regrets if r['arm']==a]) for a in ARMS if regrets])
    test=[r for r in val if 'test_likelihood' in r]
    scatter('likelihood_vs_GC_recovery','Test likelihood / time','GC AUPRC',
        [(a,[r['test_likelihood'] for r in test if r['arm']==a],[r['GC_AUPRC'] for r in test if r['arm']==a]) for a in ARMS if test])

def console(root,result):
    print('40D '+result['execution_status'])
    if result['execution_status']=='READY_TO_RUN':
        audit=json.loads((root/'preflight_validation.json').read_text())
        print('Observed-state errors',audit['observed'])
        print('Frozen-posterior errors',audit['posterior'])
        g=audit['orthogonality']['posterior']
        print('Orthogonality residual',g['orthogonality_residual'],'minimum Schur eigenvalue',g['minimum_eigenvalue_Szz_perp'],'TRF condition',g['condition_number_Spsi'])
        print(r'.\.venv-gpu\Scripts\python.exe -u -m experiments.experiment_40d_posterior_moment_fwl_separation --workers 1')
