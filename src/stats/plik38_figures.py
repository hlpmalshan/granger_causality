"""All prescribed38M figures and explicit, scope-aware scientific report."""
from src.utils.plik38_environment import configure
configure()
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.stats.plik38_support import ID,LEVELS,edge_key
from src.utils.gp_nonvar_io import _commit


def figures(root,tables,panels):
    folder=root/'plots'; folder.mkdir(exist_ok=True)
    points=pd.DataFrame([r for n in ('L0_fixed_profile','L1_row_profile','L2_row_q_profile','L3_full_nuisance_profile','complete_data_profile') for r in tables[n]])
    summaries=pd.DataFrame(tables['profile_summary'])
    def empty(ax):
        ax.text(.5,.5,'UNASSESSED / no converged profile',ha='center',va='center',transform=ax.transAxes)
    def finish(fig,name):
        fig.tight_layout(); fig.savefig(folder/name,dpi=150); plt.close(fig)
    def panel_plot(items,levels,name):
        n=max(1,len(items)); fig,axes=plt.subplots((n+1)//2,2,figsize=(12,3.4*((n+1)//2)),squeeze=False)
        for ax,item in zip(axes.ravel(),items):
            chosen=points
            if not len(chosen):
                empty(ax); continue
            for key in ID:
                chosen=chosen[chosen[key]==item[key]]
            chosen=chosen[(chosen.edge_kind==item['edge_kind']) & (chosen.scope=='PRIMARY') & chosen.converged]
            shown=False
            for level in levels:
                own=chosen[chosen.profile_level==LEVELS[level]]
                if not len(own):
                    continue
                curve=own.groupby('alpha').observed_loglik.max().sort_index()
                ax.plot(curve.index,curve-curve.max(),marker='o',markersize=3,label=LEVELS[level]); shown=True
            if not shown:
                empty(ax)
            else:
                ax.legend(fontsize=6)
            ax.axvline(0,color='grey',linestyle=':'); ax.axvline(1,color='black',linestyle='--')
            ax.set_title(edge_key(item),fontsize=8); ax.set_xlabel('alpha'); ax.set_ylabel('log likelihood minus own maximum')
        for ax in axes.ravel()[len(items):]:
            ax.axis('off')
        finish(fig,name)
    panel_plot(panels['missed'],(0,1,2),'missed_observed_profiles_L0_L1_L2.png')
    panel_plot(panels['retained'],(0,1,2),'retained_observed_profiles_L0_L1_L2.png')
    panel_plot([r for r in panels['L3'] if r['edge_kind']=='MISSED'],(0,1,2,3,4),'L3_missed_profiles.png')
    panel_plot([r for r in panels['L3'] if r['edge_kind']=='RETAINED'],(0,1,2,3,4),'L3_retained_profiles.png')
    frame=pd.DataFrame(tables['complete_vs_observed_summary']); fig,ax=plt.subplots(figsize=(6,5))
    if len(frame):
        own=frame[(frame.scope=='PRIMARY') & (frame.profile_level==LEVELS[3])]
        for kind in ('MISSED','RETAINED'):
            selected=own[own.edge_kind==kind]; ax.scatter(selected.complete_alpha,selected.observed_alpha,label=kind)
        ax.plot([0,1.25],[0,1.25],'k--'); ax.legend(); ax.set_xlabel('complete-data alpha_hat'); ax.set_ylabel('observed L3 alpha_hat')
    else:
        empty(ax)
    finish(fig,'complete_vs_observed_profiles.png')
    for metric,name in [('alpha_hat_refined','alpha_hat_missed_vs_retained.png'),('truth_loss','truth_loss_missed_vs_retained.png'),
        ('profile_curvature','profile_curvature_missed_vs_retained.png'),('W2','near_optimal_width_missed_vs_retained.png'),
        ('likelihood_alignment','likelihood_alignment_by_profile_level.png')]:
        fig,ax=plt.subplots(figsize=(9,4))
        if len(summaries):
            primary=summaries[(summaries.scope=='PRIMARY') & summaries.reliable]
            for offset,kind in ((-.15,'MISSED'),(.15,'RETAINED')):
                values=[primary[(primary.profile_level==LEVELS[level]) & (primary.edge_kind==kind)][metric].median() for level in (0,1,2,3,4)]
                ax.bar(np.arange(5)+offset,values,width=.3,label=kind)
            ax.set_xticks(range(5),['L0','L1','L2','L3','COMPLETE']); ax.set_ylabel(metric); ax.legend()
        else:
            empty(ax)
        finish(fig,name)
    for table,field,name in [('nuisance_compensation_summary','delta_01','nuisance_compensation_increment.png'),
        ('compensator_rankings','lag_vector_change_norm','top_recurrent_compensators.png')]:
        fig,ax=plt.subplots(figsize=(9,4)); frame=pd.DataFrame(tables[table])
        if len(frame):
            if table=='nuisance_compensation_summary':
                own=frame[(frame.scope=='PRIMARY') & (frame.edge_kind=='MISSED')]
                ax.bar(['L0→L1','L1→L2','L2→L3'],[own[k].median() for k in ('delta_01','delta_12','delta_23')]); ax.set_ylabel('alignment increment')
            else:
                own=frame[(frame.scope=='PRIMARY') & (frame.profile_level==LEVELS[3])]
                grouped=own.groupby('compensating_source')[field].mean().sort_values(ascending=False).head(10)
                ax.bar([str(k) for k in grouped.index],grouped.values); ax.set_ylabel('mean lag-vector change'); ax.set_xlabel('compensating source')
        else:
            empty(ax)
        finish(fig,name)
    fig,ax=plt.subplots(figsize=(9,4)); frame=pd.DataFrame(tables['multistart_diagnostics'])
    if len(frame):
        good=frame[frame.converged & (frame.scope=='PRIMARY')]
        labels=['S0_IND','S2_TRUTH','S1_FORWARD','S1_REVERSE']; arrays=[good[good.start_label==label].likelihood_gain_over_IND.dropna().values for label in labels]
        if any(len(a) for a in arrays):
            ax.boxplot([a if len(a) else [np.nan] for a in arrays]); ax.set_xticks(range(1,5),labels); ax.set_ylabel('log likelihood gain over converged IND start')
        else:
            empty(ax)
    else:
        empty(ax)
    finish(fig,'multistart_basin_comparison.png')
    frame=pd.DataFrame(tables['T_sensitivity_summary'])
    for field,name in [('alpha_hat_observed','T_sensitivity_alpha_hat.png'),('truth_loss_per_sample','T_sensitivity_truth_loss_per_sample.png'),('W2','T_sensitivity_profile_width.png')]:
        fig,ax=plt.subplots(figsize=(7,4))
        if len(frame) and frame.T_analysis_reliable.any():
            for kind,color in [('MISSED','tab:blue'),('RETAINED','tab:orange')]:
                own=frame[(frame.edge_kind==kind) & frame.T_analysis_reliable]
                for _,row in own.iterrows():
                    ax.plot([500,1000,2000],[row[f'{field}_T{T}'] for T in (500,1000,2000)],color=color,alpha=.2,linewidth=.7)
                ax.plot([500,1000,2000],[own[f'{field}_T{T}'].median() for T in (500,1000,2000)],color=color,linewidth=2.5,marker='o',label=kind)
            ax.legend(); ax.set_xlabel('T'); ax.set_ylabel(field)
        else:
            empty(ax)
        finish(fig,name)
    fig,ax=plt.subplots(figsize=(7,4)); frame=pd.DataFrame(tables['complete_vs_observed_summary'])
    if len(frame):
        own=frame[(frame.scope=='T') & (frame.profile_level==LEVELS[3])]
        for kind in ('MISSED','RETAINED'):
            subset=own[own.edge_kind==kind]
            ax.plot([500,1000,2000],[subset[subset['T']==T].RELATIVE_PROFILE_CURVATURE.median() for T in (500,1000,2000)],marker='o',label=kind)
        ax.set_xlabel('T'); ax.set_ylabel('RELATIVE_PROFILE_CURVATURE'); ax.legend()
    else:
        empty(ax)
    finish(fig,'T_sensitivity_relative_curvature.png')


def report(root,cfg,decision,tables):
    complete=decision['complete']; unknown='UNASSESSED: required profiles incomplete or unreliable.'
    summaries=tables['profile_summary']; comparisons=tables['complete_vs_observed_summary']; starts=tables['multistart_diagnostics']
    fmt=lambda value:json.dumps(value,default=lambda o:o.item() if hasattr(o,'item') else str(o),allow_nan=True,sort_keys=True)
    def primary(kind,level):
        return [r for r in summaries if r['scope']=='PRIMARY' and r['edge_kind']==kind and r['profile_level']==LEVELS[level] and r['reliable']]
    def stats(kind,level):
        rows=primary(kind,level)
        return dict(n=len(rows),**{k:float(np.median([r[k] for r in rows])) if rows else None for k in ('alpha_hat_refined','truth_loss','truth_loss_per_sample','profile_curvature','W2','likelihood_alignment')})
    geometry={kind:{f'L{level}':stats(kind,level) for level in (0,1,2,3,4)} for kind in ('MISSED','RETAINED')}
    replay=root/'replay_gate.json'; replay_text=replay.read_text() if replay.exists() else unknown
    validation=root/'native_validation.json'; validation_text=validation.read_text() if validation.exists() else unknown
    ranges=[r['start_likelihood_range'] for r in primary('MISSED',3)]
    wins={label:sum(bool(r.get('best_at_alpha')) and r['start_label']==label for r in starts) for label in ('S0_IND','S2_TRUTH','S1_FORWARD','S1_REVERSE')}
    gains={label:sum(r.get('converged',False) and r.get('likelihood_gain_over_IND',np.nan)>2 and r['start_label']==label for r in starts) for label in ('S2_TRUTH','S1_FORWARD','S1_REVERSE')}
    mechanisms={label:sum(r['mechanism']==label for r in decision['primary_mechanisms']) for label in {r['mechanism'] for r in decision['primary_mechanisms']}}
    Trows=tables['T_sensitivity_summary']
    def tvalues(field):
        return [{k:r[k] for k in (*ID,'edge_kind','T_analysis_reliable',*(f'{field}_T{T}' for T in (500,1000,2000)))} for r in Trows]
    movements=[{k:r.get(k) for k in (*ID,'edge_kind','profile_level','other_target_A_change_norm','target_B_change_norm','target_Q_change','global_A_change_norm','global_B_change_norm','global_Q_change_norm')} for r in summaries if r['scope']=='PRIMARY' and r['profile_level']==LEVELS[3]]
    response=[
        ('Did L0 reproduce38L fixed-nuisance likelihood?',replay_text),
        ('Do constrained EM profiles increase likelihood monotonically?','Accepted steps use the specified numerical allowance and are streamed in profile_convergence_diagnostics.csv. '+validation_text),
        ('Does target-row nuisance profiling move missed-edge likelihood toward truth?',fmt(tables['nuisance_compensation_summary'])),
        ('Does allowing Qii materially alter the profile?',fmt(geometry['MISSED']['L2'])+' compared with '+fmt(geometry['MISSED']['L1'])+'. Alignment increments are descriptive, without an added significance threshold.'),
        ('Does broader nuisance profiling materially alter the profile?',fmt(geometry['MISSED']['L3'])+'; compare the same selected edges in nuisance_compensation_summary.csv.'),
        ('Does the best L3 solution depend on initialization?',fmt(dict(likelihood_ranges=ranges,local_basin_count=sum(r['local_basin_dependent'] for r in primary('MISSED',3))))),
        ('How often does a truth-near start find a better likelihood basin than IND?',fmt(gains)+'; only converged same-alpha starts with a converged IND comparator are counted.'),
        ('How often does continuation discover a better basin?',fmt(gains)+' Winner counts by evaluated alpha: '+fmt(wins)),
        ('Where does observed L3 peak for missed edges?',fmt(geometry['MISSED']['L3'])),
        ('Where does observed L3 peak for retained controls?',fmt(geometry['RETAINED']['L3'])),
        ('What is the missed-edge median truth loss?',fmt(geometry['MISSED']['L3'])),
        ('What is the retained-edge median truth loss?',fmt(geometry['RETAINED']['L3'])),
        ('Are missed observed profiles flatter than retained profiles?',fmt(geometry)),
        ('Are missed profile curvatures smaller?',fmt(dict(missed=geometry['MISSED']['L3'],retained=geometry['RETAINED']['L3']))),
        ('Are near-optimal widths larger?',fmt(dict(missed=geometry['MISSED']['L3'],retained=geometry['RETAINED']['L3']))),
        ('Does the exact complete-data profile support the true edge?',fmt(geometry['MISSED']['L4'])+' Classes are in profile_classification.csv.'),
        ('Do retained-edge complete profiles support truth?',fmt(geometry['RETAINED']['L4'])),
        ('How different are observed and complete maxima?',fmt(comparisons)),
        ('Does latent marginalization cause the main information loss?',fmt(mechanisms)+'; strongest conclusions are restricted to the six prospective L3 missed instances.'),
        ('Is same-target nuisance compensation important?',fmt(tables['nuisance_compensation_summary'])),
        ('Is process-noise compensation important?',fmt(tables['nuisance_compensation_summary'])),
        ('Is broad network compensation important?',fmt(tables['nuisance_compensation_summary'])),
        ('Which recurrent edges compensate most strongly?',fmt(tables['compensator_rankings'])),
        ('Does B/TRF compensate materially?',fmt(movements)),
        ('Does Q compensate materially?',fmt(movements)),
        ('Does observed likelihood remain attenuation-favoring after full nuisance profiling?',fmt(mechanisms)),
        ('Is the likelihood instead nearly flat?',fmt(mechanisms)+' Broad weak profiles take conservative priority when descriptive criteria overlap.'),
        ('Is there evidence for multiple local basins?',fmt(dict(ranges=ranges,counts=mechanisms))),
        ('Is historical IND trapped away from a better truth-like basin?',decision['primary_diagnosis']+'; this is local multistart evidence, never proof of a global maximum.'),
        ('Does increasing T from500 to1000 improve the observed profile?',fmt(Trows)),
        ('Does increasing T from1000 to2000 improve it?',fmt(Trows)),
        ('Does alpha_hat move toward1?',fmt(tvalues('alpha_hat_observed'))),
        ('Does truth loss per sample decrease with T?',fmt(tvalues('truth_loss_per_sample'))),
        ('Does curvature per sample increase?',fmt(tvalues('profile_curvature_per_sample'))),
        ('Does width shrink?',fmt(tvalues('W2'))),
        ('Does the complete-data profile improve with T?',fmt(tvalues('alpha_hat_complete'))),
        ('Are retained edges consistently better identified?',fmt(geometry)+'; T-specific comparisons: '+fmt(Trows)),
        ('Is the limitation finite-sample or persistent throughT2000?',fmt([{k:r[k] for k in (*ID,'edge_kind','T_interpretation')} for r in Trows])+' No asymptotic consistency or permanent structural impossibility is inferred.'),
        ('What is the final pipeline diagnosis?',decision['primary_diagnosis']),
        ('What algorithmic family should be tested next?',decision['NEXT_EXPERIMENT']),
    ]
    lines=['# Experiment38M scientific report','Execution: '+decision['execution_status']+'. Complete: '+str(complete)+'.',
        'The22 historical missed instances and matched retained controls are frozen from38L. L3 uses six prospectively selected missed instances plus their controls; the strongest primary diagnosis uses that six-instance panel, not unprofiled members of the22. Observation replicates share latent trajectories; network seeds remain scientific clusters.',
        'Observed profiles use exact historical Kalman innovations, initial-state, q20 input and999-transition posterior moment conventions. The validated forward-only likelihood omits RTS storage/computation only. Level2/3 Q updates are unpenalized likelihood updates with floor1e-8, without Q010 shrinkage; T-specific IND baselines retain the exact historical shrinkage/ARD/projection/convergence policy.',
        'All tested lag vectors remain fixed. Free parameters are damped jointly to satisfy radius<0.995 and the specified numerical monotonicity allowance. No post-hoc eigenvalue projection or A rescaling is performed. Starts outside the stable parameter space are flagged rather than silently modified.',
        'L1/L2 are LOCAL_PROFILE_LIKELIHOOD; L3 is BEST_MULTISTART_LOCAL_PROFILE. Only converged candidates define sampled profile maxima. Best nonconverged iterates and complete traces remain saved, but cannot certify profile geometry. Widths and PROFILE_CURVATURE are descriptive, not confidence intervals or Fisher information.',
        'The exact complete-data control conditions on the first five known latent states and usesT-p transitions. It maximizes the Gaussian conditional transition likelihood analytically, without the observed-profile stability restriction. Other rows contribute an alpha-independent optimized constant. This conditioning and parameter-space distinction is explicit in the point tables.',
        'Retained controls use the new IND-to-truth interpolation. Their alpha0 endpoints match38L knockdown level1; their new truth endpoints are checked against the historical38L likelihood engine, not falsely labeled as existing saved38L points.',
        'Common-prefix error checks and any independent-panel seed offset are saved. A failed prefix match never reuses the historicalT1000 baseline. OnlyT500/1000/2000 are studied. Identical historicalT1000 profiles are reused if exact prefix validation passes.',
    ]
    for i,(question,answer) in enumerate(response,1):
        lines.append(f'## {i}. {question}\n\n'+(answer if complete or i in (1,2,39,40) else 'Partial/unassessed evidence only. '+answer))
    lines.append('Closed branches: '+fmt(cfg['closed_branches']))
    temporary=root/'scientific_report.pending.md'; temporary.write_text('\n\n'.join(lines)+'\n',encoding='utf8'); _commit(temporary,root/'scientific_report.md')
