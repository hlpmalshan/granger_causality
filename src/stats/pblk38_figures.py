"""38L mechanism plots and all forty explicit report answers."""
from src.utils.pblk38_environment import configure
configure()
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import matplotlib.pyplot as plt
from src.stats.pblk38_support import REGIMES
from src.stats.pblk38_attribution import EDGE_METRICS


def save_figures(root,tables,decision):
    folder=root/'plots'; folder.mkdir(parents=True,exist_ok=True)
    primary=pd.DataFrame(tables['pm_ols_recovery_summary'])
    def finish(fig,name):
        fig.tight_layout(); fig.savefig(folder/name,dpi=150); plt.close(fig)
    def empty(ax,text='UNASSESSED: required work incomplete'):
        ax.text(.5,.5,text,ha='center',va='center',transform=ax.transAxes)
    def regime_plot(rows,metric,name):
        frame=pd.DataFrame(rows); fig,ax=plt.subplots(figsize=(9,4))
        if len(frame) and metric in frame:
            values=[float(frame[frame.regime==r][metric].mean()) for r in REGIMES]
            ax.bar(REGIMES,values); ax.set_ylabel(metric)
        else:
            empty(ax)
        finish(fig,name)
    for metric,name in [('A_norm_AUPRC','AUPRC_by_hybrid_regime.png'),('MISSED_ACTIVE_TOPK_FRACTION','missed_topK_by_hybrid_regime.png'),
        ('MISSED_ACTIVE_RANK_MEDIAN','missed_rank_by_hybrid_regime.png'),('state_NRMSE','state_NRMSE_by_hybrid_regime.png'),
        ('GC_AONLY_AUPRC','GC_AUPRC_by_hybrid_regime.png')]:
        # Count-pooled recovery and pooled missed medians come from clustered
        # summaries, not a mean of dataset medians.
        rows=[r for r in tables['network_cluster_summary'] if r['aggregation_level']=='POOLED']
        regime_plot(rows,metric,name)
    regime_plot(tables['observed_likelihood_summary'],'observed_loglik','observed_loglik_by_hybrid_regime.png')
    fig,ax=plt.subplots(figsize=(9,4)); frame=pd.DataFrame(tables['posterior_moment_distance'])
    if len(frame):
        for field in ('G_relF','H_relF'):
            ax.plot(REGIMES,[frame[frame.regime==r][field].mean() for r in REGIMES],marker='o',label=field)
        ax.legend(); ax.set_ylabel('relative Frobenius difference from TTT')
    else:
        empty(ax)
    finish(fig,'moment_distance_by_hybrid_regime.png')
    fig,axs=plt.subplots(1,2,figsize=(11,4)); decomposed=[r for r in tables['moment_decomposition_summary'] if r['aggregation_level']=='POOLED' and r['regime']=='III']
    for ax,metric in zip(axs,('A_norm_AUPRC','MISSED_ACTIVE_RANK_MEDIAN')):
        if decomposed:
            ax.bar([r['decomposition'] for r in decomposed],[r[metric] for r in decomposed]); ax.set_title(metric)
        else:
            empty(ax)
    finish(fig,'gram_vs_cross_decomposition.png')
    for table,name,kind in [('shapley_attribution','shapley_A_B_Q_by_metric.png','share'),
        ('factorial_effects','factorial_interactions_by_metric.png','loss_effect')]:
        rows=[r for r in tables[table] if r['aggregation_level']=='POOLED']
        labels=list(EDGE_METRICS)+['A_active_RMSE','state_NRMSE']; fig,axs=plt.subplots(4,2,figsize=(13,13))
        for ax,metric in zip(axs.ravel(),labels):
            own=[r for r in rows if r['metric']==metric]
            if table=='factorial_effects':
                own=[r for r in own if r['effect_name'].startswith('interaction_')]
            if own:
                ax.bar([r.get('block',r.get('effect_name','')) for r in own],[r[kind] for r in own]); ax.axhline(0,color='black',linewidth=.5)
            else:
                empty(ax)
            ax.set_title(metric)
        finish(fig,name)
    pressures=pd.DataFrame(tables['pressure_hybrid_summary']); fig,ax=plt.subplots(figsize=(9,4))
    if len(pressures):
        ax.bar(REGIMES,[pressures[pressures.regime==r].pressure_rank.median() for r in REGIMES]); ax.set_ylabel('historical missed-edge pressure median rank')
    else:
        empty(ax,'No completed missed-edge pressure observations')
    finish(fig,'pressure_rank_by_hybrid_regime.png')
    if not decision['PHASE_B_OPENED']:
        return
    response_fields=[('missed_edge_response','missed_edge_Rout_vs_Rin.png','R_in','R_out'),
        ('missed_edge_response','missed_edge_pressure_vs_intervention.png','level','pressure_group_norm'),
        ('missed_edge_response','missed_edge_likelihood_vs_intervention.png','level','delta_loglik'),
        ('retained_edge_response','retained_edge_Rout_vs_Rin.png','R_in','R_out')]
    ids=['network_seed','replicate','rho_u','target','source','matched_missed_source']
    for table,name,x,y in response_fields:
        frame=pd.DataFrame(tables[table]); fig,ax=plt.subplots(figsize=(7,5))
        if len(frame):
            for _,curve in frame.groupby(ids,dropna=False):
                curve=curve.sort_values('level').copy(); curve['delta_loglik']=curve.observed_loglik-curve.observed_loglik.iloc[0]
                ax.plot(curve[x],curve[y],color='grey',alpha=.25,linewidth=.7)
            values=[]
            for level,curve in frame.groupby('level'):
                if y=='delta_loglik':
                    base=frame[frame.level==0][ids+['observed_loglik']].rename(columns={'observed_loglik':'baseline'})
                    aligned=curve.merge(base,on=ids); yy=(aligned.observed_loglik-aligned.baseline).median()
                else:
                    yy=curve[y].median()
                values.append((curve[x].median(),yy))
            ax.plot(*np.array(values).T,color='black',linewidth=2.5,label='median')
            if x=='R_in':
                lo=min(frame.R_in.min(),frame.R_out.min(),0); hi=max(frame.R_in.max(),frame.R_out.max(),1)
                ax.plot([lo,hi],[lo,hi],'--',color='tab:red',label='identity')
            ax.set_xlabel(x); ax.set_ylabel(y); ax.legend()
        else:
            empty(ax)
        finish(fig,name)
    curves=pd.DataFrame(tables['edge_response_summary']); fig,ax=plt.subplots(figsize=(7,4))
    groups=[]; labels=[]
    if len(curves):
        for kind in ('MISSED','RETAINED','NULL'):
            v=curves[curves.kind==kind].response_slope.dropna().values
            if len(v):
                groups.append(v); labels.append(kind)
    if groups:
        ax.boxplot(groups); ax.set_xticks(range(1,len(labels)+1),labels); ax.set_ylabel('descriptive OLS response slope')
    else:
        empty(ax)
    finish(fig,'missed_vs_retained_response_slope.png')
    frame=pd.DataFrame(tables['missed_edge_response']); fig,ax=plt.subplots(figsize=(8,5))
    if len(frame):
        grid=frame.pivot_table(index=ids,columns='level',values='R_out'); plot=ax.imshow(grid,aspect='auto'); fig.colorbar(plot,ax=ax,label='R_out')
        ax.set_xticks(range(len(grid.columns)),[str(v) for v in grid.columns]); ax.set_xlabel('intervention c'); ax.set_ylabel('missed dataset-edge instance')
    else:
        empty(ax)
    finish(fig,'edge_response_heatmap.png')


def report(root,cfg,decision,tables,pooled,by_stratum):
    attrs=pooled['attributions']; values=pooled['values']; full=decision['phaseA_complete']
    unknown='UNASSESSED: required work incomplete.'
    fmt=lambda v:json.dumps(v,default=lambda o:o.item() if hasattr(o,'item') else str(o),allow_nan=True,sort_keys=True)
    def fractions(regime,field='degradation'):
        return fmt({m:a[field][regime] for m,a in attrs.items()}) if full else unknown
    def leaders(metrics):
        return fmt({m:max('ABQ',key=lambda b:attrs[m]['phi'][b]) for m in metrics if m in attrs and attrs[m]['positive_degradation']}) if full else unknown
    def metric_by_regime(metric):
        return {r:v.get(metric,np.nan) for r,v in values.items()}
    pressure=pd.DataFrame(tables['pressure_hybrid_summary']); likelihood=pd.DataFrame(tables['observed_likelihood_summary'])
    likelihood_means={r:float(likelihood[likelihood.regime==r].observed_loglik.mean()) for r in REGIMES} if len(likelihood) else {}
    best=max(likelihood_means,key=likelihood_means.get) if full else 'UNASSESSED'
    rank_alignment=np.nan
    if full:
        rank_alignment=float(np.corrcoef(rankdata([likelihood_means[r] for r in REGIMES]),rankdata([values[r]['A_norm_AUPRC'] for r in REGIMES]))[0,1])
    replay=root/'posterior_replay_gate.json'; gate=json.loads(replay.read_text()) if replay.exists() else {}
    momentdist=pd.DataFrame(tables['posterior_moment_distance'])
    dist={r:{f:float(momentdist[momentdist.regime==r][f].mean()) for f in ('G_relF','H_relF')} for r in ('ITT','TIT','TTI')} if len(momentdist) else {}
    uncertain={r:values[r].get('posterior_variance_trace_mean') for r in ('TTT','ITT','TIT','TTI','III') if r in values}
    network_decisions=[r for r in tables['phaseA_decision_summary'] if r['aggregation_level']=='NETWORK']
    rho_decisions=[r for r in tables['phaseA_decision_summary'] if r['aggregation_level']=='RHO']
    b=decision['phaseB']; phaseBtext=fmt(b) if decision['phaseB_complete'] else 'UNASSESSED: Phase B not completed/opened.'
    answers=[
        ('Did TTT reproduce 38K TRUE_POST?',fmt(gate.get('TTT',unknown))),
        ('Did III reproduce 38K IND_POST?',fmt(gate.get('III',unknown))),
        ('What is the total TTT to III degradation?',fmt({m:a['total_degradation'] for m,a in attrs.items()}) if full else unknown),
        ('How much degradation is produced by replacing only A?',fractions('ITT')),
        ('How much by replacing only B?',fractions('TIT')),
        ('How much by replacing only Q?',fractions('TTI')),
        ('Which single block has the largest Shapley attribution?',leaders(attrs)),
        ('Is the conclusion consistent across AUPRC, recall, missed-edge ranking, and GC?',leaders(EDGE_METRICS)+' Primary decision: '+decision['primary_diagnosis']+'. Secondary Group Lasso values are reported separately and never override OLS.'),
        ('Are there major AB, AQ, or BQ interactions?',fmt({k:v for k,v in decision['phaseA'].items() if 'INTERACTION_MATERIAL' in k})),
        ('Is there an important three-way interaction?',fmt(decision['phaseA'].get('ABQ_INTERACTION_MATERIAL',False)) if full else unknown),
        ('Which block most degrades latent-state recovery?',leaders(['state_NRMSE'])),
        ('Which block most changes posterior uncertainty?',fmt(uncertain)+' These are posterior variance-trace means; no extra materiality threshold is imposed.'),
        ('Which block most degrades the posterior Gram?',fmt(dist)),
        ('Which block most degrades the posterior cross moment?',fmt(dist)),
        ('Is Gram error or cross-moment error more important?',decision['secondary_moment_diagnosis']+'; see D0–D3 in moment_decomposition_summary.csv.'),
        ('Does fixing only A inside the IND context rescue performance?',fractions('TII','recovery')),
        ('Does fixing only B rescue performance?',fractions('ITI','recovery')),
        ('Does fixing only Q rescue performance?',fractions('IIT','recovery')),
        ('Does any hybrid posterior approach TRUE_POST performance?',fmt([r for r in REGIMES if r not in ('TTT','III') and sum(attrs[m]['positive_degradation'] and attrs[m]['degradation'][r]<=.25 for m in EDGE_METRICS)>=4]) if full else unknown),
        ('Which block most affects the historical missed edges?',leaders(['MISSED_ACTIVE_TOPK_FRACTION','MISSED_ACTIVE_RANK_MEDIAN','MISSED_ACTIVE_NORM_RATIO'])),
        ('Which block most changes their Yule–Walker pressure rank?',fmt({r:float(pressure[pressure.regime==r].pressure_rank.median()) for r in REGIMES}) if len(pressure) else unknown),
        ('Are the results consistent across networks?',fmt(network_decisions)),
        ('Are results different for rho_u=0 versus 0.95?',fmt(rho_decisions)),
        ('Does high stimulus correlation strengthen B-related degradation?',fmt({str(ids):{m:a['shares']['B'] for m,a in part['attributions'].items()} for (level,ids),part in by_stratum.items() if level=='RHO'}) if full else unknown),
        ('Does Q mainly alter uncertainty while leaving state means similar?',fmt(dict(state_NRMSE=metric_by_regime('state_NRMSE'),posterior_variance_trace=uncertain))+' No unapproved similarity cutoff is inferred.'),
        ('Does A alter both state means and posterior recurrent moments?',fmt(dict(state_NRMSE=metric_by_regime('state_NRMSE'),moment_distances=dist))),
        ('Does the observed likelihood favor TTT or III?',fmt({k:likelihood_means.get(k) for k in ('TTT','III')}) if full else unknown),
        ('Which hybrid has highest observed likelihood?',str(best)+'; '+fmt(likelihood_means)),
        ('Is good network recovery aligned with observed likelihood?',f'Descriptive rank correlation over eight regimes: {rank_alignment:g}. No p-value or likelihood/recovery equivalence is claimed.' if full else unknown),
        ('Is Phase B opened?',str(decision['PHASE_B_OPENED']) if full else unknown),
        ('Does restoring a missed edge increase its own posterior pressure?',phaseBtext),
        ('Does the one-step output edge increase as input is restored?',phaseBtext),
        ('Are missed-edge curves different from retained controls?',fmt(tables['edge_response_summary']) if decision['phaseB_complete'] else unknown),
        ('Are injected null edges self-reinforcing?','Optional null controls were not requested; UNASSESSED.' if not cfg['include_null_controls'] else phaseBtext),
        ('Does likelihood favor the attenuated or restored edge?',phaseBtext),
        ('Is there evidence for an edge-specific low-edge self-reinforcing state?',phaseBtext+' This diagnostic does not prove bistability.'),
        ('What is the single best-supported degradation mechanism?',decision['primary_diagnosis']),
        ('What specific algorithmic family should be investigated next?',decision['NEXT_EXPERIMENT']),
        ('Which research branches should remain closed?','Full Dantzig EM, Lyu inference extension, noise-aware independent YW, and new sparse-optimizer search remain closed.'),
        ('Is dimensional scaling justified?','No. SCALE_READY=false.'),
    ]
    lines=['# Experiment 38L scientific report',
        'Status: '+decision['execution_status']+'. Complete: '+str(decision['complete'])+'.',
        'One frozen posterior per parameter configuration; no A/B/Q feedback. C and R remain true. Historical999-transition moments, initial lag treatment and q20 prehistory are unchanged. AONLY always uses true Q. Raw unstable coefficients are labeled by the inherited recovery diagnostics and are not projected.',
        'PM_OLS is the information probe. Group Lasso is secondary, uses the frozen38K MATCHED_K path, and cannot select the dominant block independently. Completed TTT/III group estimates are reused only after exact posterior replay.',
        'Exact Shapley shares are signed and unclipped. Factorial effects equal the orthogonal contrast divided by4; regression coefficients are half the effect. Interaction effect magnitudes divided by endpoint degradation are diagnostics, not additive shares: even-order interactions cancel in the TTT-to-III endpoint difference.',
        'Network seeds are scientific clusters; observation replicates are repeated observations. Pooled missed-edge ranks use all fixed historical missed instances. Phase B is a POSTERIOR_RESPONSE_MAP, not the historical penalized EM map. Truth interventions are synthetic diagnostics and not operational initialization strategies.',
        'Interpretation rules and optional null-control policy were fixed before outcomes in experiment_config.json. Undefined or nonpositive degradation cannot establish a dominance claim. Missing phases remain unassessed.',
    ]
    lines.extend('## '+str(i)+'. '+question+'\n\n'+answer for i,(question,answer) in enumerate(answers,1))
    temporary=root/'scientific_report.pending.md'; temporary.write_text('\n\n'.join(lines)+'\n',encoding='utf8')
    from src.utils.gp_nonvar_io import _commit
    _commit(temporary,root/'scientific_report.md')
