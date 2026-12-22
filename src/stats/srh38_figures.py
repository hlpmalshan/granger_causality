"""38H figures and numerical answers, including honest closed-gate reports."""
import json
import numpy as np
import pandas as pd
from src.stats.srh38_support import BASE,HARD,METHODS,method


def scientific_report(root,summary,decision,pooled,edges,targets):
    selected=method(decision['selected_kappa']) if decision.get('selected_kappa') is not None else None
    comparison=summary[summary.method.isin([HARD,selected])] if not summary.empty else summary
    lines=['# Experiment 38H',f"Execution: {decision['execution_status']}. Primary diagnosis: {decision['overall_diagnosis']}.",
        'The frozen 38F top-8 alpha/moment union determines prior family, not coefficient admissibility. Core edges keep eta=.25 GP-ARD; rescue edges have fixed independent precision kappa*d_ij and no ARD state; self precision remains 1e-4. All finite-kappa coefficients are estimable.',
        'Normalization uses the exact converged IND likelihood S_zz/Q_ii once per case, before candidate fitting. Rescue coefficients start at IND values, not zero. Full conditional A-row covariance, joint A/Theta means, q20 TRF basis, stability projection, conditional recentering and staged 1600-iteration accounting are retained.',
        'Explicitly approved Q difference: historical 38F point-A residual Q omits coefficient uncertainty. 38H adds tr(S_zz Cov(A_i))/N_eff for the full row, including self/core/rescue and all cross-predictor terms, then applies the unchanged Q_FIX010 shrinkage and floor. Theta remains point-estimated. This simultaneous required Q change limits attribution of differences solely to support architecture.',
        'AONLY uses fitted A with true Q; END_TO_END uses fitted A and Q. Both use the unchanged production transfer GC and can include indirect paths. Neither is a pure direct-edge deletion statistic. Direct coefficient error on the historically missed population is therefore essential evidence.',
        'Missed-active lag-vector RMSE is sqrt(mean ||a_hat-a_true||^2) pooled over edge instances. Empty populations remain NA and do not count as rescue failures. Original FP95 sets are frozen per dataset using null GC >= the historical Q95, including ties. Transfer GC for hard-zero direct edges is not forced to zero.',
        'Triage safety uses paired six-case means. Full-development recovery/safety uses pooled development evidence, with network rescue directions and >=8/9 convergence per rho. Confirmation tests the frozen candidate at both rho values; network consistency is separately assessed. Observation replicates are not independent scientific networks.',
        'No new HFD, p-values, FDR, final uncertainty calibration or scaling is performed. Native coefficient/group coverage is NATIVE_POSTERIOR_DIAGNOSTIC_ONLY. LGC is an isolated secondary phase after committing main outputs; missing values are NA and never affect selection or gates.']
    questions=[('Did any finite strength provide a safe operating point?',None),('Which kappa was selected and why?',None),
        ('Did historically missed coefficients improve?',['MISSED_ACTIVE_LAG_VECTOR_RMSE','MISSED_ACTIVE_RMSE_REDUCTION']),
        ('What fraction of missed edge instances improved?',['MISSED_ACTIVE_IMPROVED_FRACTION','MISSED_ACTIVE_IMPROVED_10PCT_FRACTION','MISSED_ACTIVE_IMPROVED_20PCT_FRACTION']),
        ('Were the strongest missed edges recovered?',None),('Did missed-edge AONLY GC improve?',['MISSED_ACTIVE_GC_AONLY_NRMSE','MISSED_ACTIVE_GC_AONLY_INTEGRATED_RMSE']),
        ('Did missed-edge END_TO_END GC improve?',['MISSED_ACTIVE_GC_ENDTOEND_NRMSE','MISSED_ACTIVE_GC_ENDTOEND_INTEGRATED_RMSE']),
        ('How much rescue-null coefficient leakage appeared?',['RESCUE_NULL_A_RMSE','RESCUE_NULL_A_NORM_Q95']),
        ('How much rescue-null AONLY GC leakage appeared?',['RESCUE_NULL_GC_AONLY_MEAN','RESCUE_NULL_GC_AONLY_Q95']),
        ('Was zero-A recovery preserved?',['A_zero_RMSE']),('Was active-A recovery preserved?',['A_active_RMSE']),
        ('Was B recovery preserved?',['B_RMSE']),('Was H_u preserved?',['H_u_NRMSE','H_u_correlation']),
        ('Was Q preserved?',['Q_RMSE','Q_relative_error']),('Was state recovery preserved?',['state_MSE']),
        ('Was GC NRMSE preserved?',['GC_NRMSE']),('Was GC AUPRC preserved?',['GC_AUPRC']),
        ('Was mean FP-GC controlled?',['FP_GC_ENERGY_MEAN']),('Did FP-GC Q95 decrease?',['FP_GC_ENERGY_Q95']),
        ('Did the original FP95 edges lose energy?',['OLD_FP95_TOTAL_ENERGY_CHANGE','OLD_FP95_RETAINED_TOTAL_ENERGY_CHANGE']),
        ('Is compensation reallocation supported?',None),('Was initialization influential?',None),
        ('What effective sparsity emerged?',None),('Does this support the hard-exclusion hypothesis?',None),
        ('Is the 20-source estimator ready to freeze?',None),('Is scale validation justified?',None)]
    for index,(question,metrics) in enumerate(questions,1):
        lines.append(f'\n## {index}. {question}')
        if metrics:
            if comparison.empty or selected is None:
                lines.append('No selected-candidate comparison yet; complete triage evidence remains in per_run_metrics.csv and the edge population tables.')
            else:
                columns=['scope','rho_u','method']+[m for m in metrics if m in comparison]
                lines.append('```csv\n'+comparison[columns].to_csv(index=False).strip()+'\n```')
        elif index in (1,2):
            p=root/'triage_decision.json'
            if p.exists():
                triage=json.loads(p.read_text()); selection=triage['selection']
                lines.append(json.dumps(selection,indent=2) if index==2 else f"Eligible candidates: {sum(r['eligible'] for r in triage['candidates'])}/6; selected: {selection['selected']}.")
            else:
                lines.append('Triage has not completed; no strength has been selected.')
        elif index==5:
            if edges.empty:
                lines.append('Not yet assessed.')
            else:
                f=edges[edges.missed_active_38f & (edges.method==selected)].sort_values('true_group_norm',ascending=False)
                columns=['scope','network_seed','replicate','rho_u','target','source','true_group_norm','estimated_group_norm','lag_vector_error_reduction']
                lines.append('```csv\n'+f[columns].head(12).to_csv(index=False).strip()+'\n```' if len(f) else 'No selected-candidate missed-edge results yet.')
        elif index==21:
            lines.append('COMPENSATION_REALLOCATION_SUPPORTED: '+str(decision['compensation_supported']))
            lines.append(json.dumps(decision.get('network_consistency',{}).get('compensation',[]),indent=2))
            lines.append('Requires coefficient and AONLY recovery plus reduced original retained-FP95 energy in every assessed network/rho cluster; this is descriptive, not a causal proof.')
        elif index==22:
            p=root/'initialization_sensitivity.json'; lines.append(p.read_text() if p.exists() else 'Not opened before kappa selection; secondary check remains unassessed.')
        elif index==23:
            columns=['scope','rho_u','method']+[c for c in comparison if c.startswith(('offdiag_group','core_group','rescue_group','fraction_rescue'))]
            lines.append('```csv\n'+comparison[columns].to_csv(index=False).strip()+'\n```' if not comparison.empty else 'Not yet assessed.')
            lines.append('All edges being estimable is not reported as support recall=1. Norm thresholds are descriptive only.')
        elif index==24:
            lines.append('Interpret the paired missed-edge recovery and network evidence above. The approved uncertainty-aware Q change prevents isolating hard exclusion as the sole cause from this comparison alone. No conclusion is drawn for unopened phases.')
        elif index==25:
            lines.append('Freeze eligible: '+str(decision['overall_diagnosis']=='SOFT_RESCUE_VALIDATED'))
        else:
            lines.append('SCALE_READY: '+str(decision['scale_ready'])+'. Partial outcomes are not automatically promoted when minor-residual criteria are qualitative.')
    lines.append('\n## Frozen gate results\n\n'+json.dumps(decision,indent=2))
    (root/'scientific_report.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')


def figures(root,summary,edges,targets,selection):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=root/'plots'; folder.mkdir(exist_ok=True)
    triage=pd.read_csv(root/'triage_summary.csv')
    maps=[('kappa_vs_missed_active_RMSE','MISSED_ACTIVE_LAG_VECTOR_RMSE'),
        ('kappa_vs_missed_active_improved_fraction','MISSED_ACTIVE_IMPROVED_FRACTION'),
        ('kappa_vs_A_zero_RMSE','mean_A_zero_RMSE'),('kappa_vs_rescue_null_norm_q95','RESCUE_NULL_A_NORM_Q95'),
        ('kappa_vs_rescue_null_AONLY_GC_q95','RESCUE_NULL_GC_AONLY_Q95'),('kappa_vs_GC_AUPRC','mean_GC_AUPRC'),
        ('kappa_vs_GC_NRMSE','mean_GC_NRMSE'),('kappa_vs_FP_GC_Q95','mean_FP_GC_ENERGY_Q95'),
        ('kappa_vs_FP_GC_mass','mean_FP_GC_MASS_FRACTION')]
    for filename,column in maps:
        fig,ax=plt.subplots(figsize=(7,4))
        if 'kappa' in triage and column in triage:
            f=triage.sort_values('kappa'); ax.plot(f.kappa,f[column],marker='o'); ax.set_xscale('log',base=2)
            ax.set_xticks([.25,.5,1,2,4,8],labels=['.25','.5','1','2','4','8'])
        ax.set_xlabel('kappa (six fixed development anchors)'); ax.set_ylabel(column)
        fig.tight_layout(); fig.savefig(folder/(filename+'.png'),dpi=130); plt.close(fig)
    winner=selection.get('method') if selection.get('selected') else None
    soft=edges[edges.method.eq(winner)] if not edges.empty and winner else edges[edges.method.isin(METHODS)] if not edges.empty else edges
    def scatter(filename,frame,x,y,xlabel=None,ylabel=None,diagonal=False):
        fig,ax=plt.subplots(figsize=(6,5))
        if not frame.empty:
            ax.scatter(frame[x],frame[y],s=16,alpha=.65)
            if diagonal:
                values=np.r_[frame[x],frame[y]]; values=values[np.isfinite(values)]
                if len(values):
                    lo,hi=float(values.min()),float(values.max()); ax.plot([lo,hi],[lo,hi],color='grey',linestyle='--')
        ax.set_xlabel(xlabel or x); ax.set_ylabel(ylabel or y)
        fig.tight_layout(); fig.savefig(folder/(filename+'.png'),dpi=130); plt.close(fig)
    missed=soft[soft.missed_active_38f] if not soft.empty else soft
    tail=soft[soft.was_38f_FP95] if not soft.empty else soft
    scatter('missed_active_true_vs_est_norm',missed,'true_group_norm','estimated_group_norm',diagonal=True)
    scatter('missed_active_lag_vector_error_38f_vs_soft',missed,'hard_zero_lag_vector_error','soft_lag_vector_error',diagonal=True)
    scatter('old_FP95_GC_38f_vs_soft',tail,'OLD_FP95_GC_38F','OLD_FP95_GC_SOFT',diagonal=True)
    target=targets[targets.method.eq(winner)] if not targets.empty and winner else targets[targets.method.isin(METHODS)] if not targets.empty else targets
    scatter('target_compensation_energy_38f_vs_soft',target,'TARGET_COMPENSATION_FP_ENERGY_38F','TARGET_COMPENSATION_FP_ENERGY_SOFT',diagonal=True)
    scatter('compensation_recovery_vs_FP_change',target,'missed_active_RMSE_reduction','TARGET_COMPENSATION_FP_ENERGY_CHANGE')
    for filename,metric in [('A_active_RMSE_38f_vs_soft','A_active_RMSE'),('A_zero_RMSE_38f_vs_soft','A_zero_RMSE'),
        ('B_RMSE_38f_vs_soft','B_RMSE'),('state_MSE_38f_vs_soft','state_MSE')]:
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for ax,rho in zip(axes,(0.,.95)):
            if not summary.empty:
                labels=[HARD,winner] if winner else [HARD]
                f=summary[summary.rho_u.eq(rho)&summary.method.isin(labels)]
                for scope,g in f.groupby('scope'):
                    g=g.set_index('method'); ax.plot(['38F','soft'],[g.loc[HARD,metric] if HARD in g.index else np.nan,
                        g.loc[winner,metric] if winner in g.index else np.nan],marker='o',label=scope)
                if ax.get_legend_handles_labels()[0]:
                    ax.legend()
            ax.set_title(f'rho={rho}'); ax.set_ylabel(metric)
        fig.tight_layout(); fig.savefig(folder/(filename+'.png'),dpi=130); plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(max(8,min(18,len(missed)*.25)),7),sharex=True)
    if not missed.empty:
        f=missed.reset_index(drop=True); x=np.arange(len(f))
        for ax,truth,hard,estimate in [(axes[0],f.true_group_norm,np.zeros(len(f)),f.estimated_group_norm),
            (axes[1],f.true_integrated_GC,f.HARD_GC_AONLY_estimate,f.GC_AONLY_estimate)]:
            ax.plot(x,truth,'o',label='true'); ax.plot(x,hard,'x',label='38F'); ax.plot(x,estimate,'.',label='soft'); ax.legend()
    axes[0].set_ylabel('missed-edge coefficient norm'); axes[1].set_ylabel('AONLY integrated transfer GC')
    axes[1].set_xlabel('historically missed active edge instance (network/replicate/rho/edge)')
    fig.tight_layout(); fig.savefig(folder/'missed_edge_paired_recovery.png',dpi=130); plt.close(fig)
