"""38I numerical report and descriptive figures; no inferential calibration."""
import json
import numpy as np
import pandas as pd
from src.stats.ncyw38_support import ALL_METHODS,ALIASES,ORACLE,NAIVE,NC,HOYW,IND,HARD


def scientific_report(root,summary,support,missing,escape,decision,values):
    lines=['# Experiment 38I',f"Execution: {decision['execution_status']}. Primary diagnosis: {decision['primary_diagnosis']}.",
        'The new fit is independent GLS projection plus one raw moment/IV solve. No Kalman/RTS, EM, VB, ARD, GP, HFD or bootstrap enters projection or coefficient estimation. The separate observed-likelihood filter is used only for implementation qualification and the gated development profile phase.',
        'Approved boundary resolution: all four new estimators use observed t=10..999 (N_eff=990), without inventing sensor/latent ghost observations. The exact observed q20 input prehistory and uncentered/no-intercept convention are retained. Historical IND and hard-38F A/B/Q/support are reused without refitting; they were trained using the original 999 latent transitions. Their training-window difference is explicit, and 38D ceilings are contextual only after exact array and input-prehistory matches.',
        'C must have full column rank. W is formed by Cholesky solves, with a whitened QR fallback. V=WRW.T is checked against the information-covariance formula. The R=0 SVD branch is only a controlled qualification case.',
        'NC subtracts blockdiag(I_p kron V,0) from the Gram, with no cross-moment correction. Oracle and naive use the same numerical solve convention without this subtraction. The fixed Gram eigenvalue floor is max(1e-10,lambda_max/1e8); raw eigenvalues, repair and weak-geometry flags are preserved. HOYW is the specified project-specific higher-lag VARX/IV adaptation, not a reproduction of a published implementation.',
        'No A stability projection or shrinkage is applied to moment coefficients. Raw coefficient norms/ranks remain primary. GC uses the unchanged production transfer definition and includes indirect paths. An unstable raw VAR has algebraic transfer diagnostics, not an established stationary-GC interpretation. Overflowing response diagnostics remain NA with recorded status.',
        'For every moment method, diagnostic Q uses the same GLS-proxy residual: S_e - V - sum A_k V A_k.T. Its raw full matrix is retained, including negatives; Q_FIX010 is applied literally to the diagonal, followed by the historical floor. No EM or posterior-A uncertainty is introduced. Profiles use only the exact saved 38F point-A-policy B/Q, never the 38H Q policy.',
        'Within-target ranks use ascending source ties. Fixed K means the historical number of off-diagonal sources per target, with self outside the budget. TOP2 escape candidates are diagnostic only and are never integrated into 38F here. Truth only evaluates populations or labels the separate six-instance historical diagnostic panel.',
        'Network seed is the scientific cluster. Pooled edge-instance results and three-network consistency are reported separately; the observation replicates are not independent latent networks. Confirmation materiality and profile rules were explicitly approved before outcomes. Profiles are development-only, optional 5D refinement is disabled, and likelihood gains are not p-values or FDR inputs.']
    def table(frame,columns):
        if frame.empty:
            return 'Not yet assessed; unopened or incomplete phases remain unassessed.'
        return '```csv\n'+frame[[c for c in columns if c in frame]].to_csv(index=False).strip()+'\n```'
    ids=['scope','rho_u','method']
    questions=[('Was C full-rank and numerically invertible?',None),('Did WC approximate I?',None),
        ('Did empirical proxy-noise covariance agree with V?',None),('Was proxy noise approximately white?',None),
        ('Did true-state moments match direct oracle least squares?',None),
        ('How much measurement-noise bias affected naive VARX?',['A_active_RMSE','active_lag_vector_RMSE']),
        ('Did correction improve recurrent coefficients?',['A_active_RMSE','A_zero_RMSE']),
        ('Did NC improve edge AUPRC/AUROC?',['A_norm_AUPRC','A_norm_AUROC']),
        ('Did fixed-cardinality support recall improve?',None),('Did minimum-network recall improve?',None),
        ('What happened on network 370102?',None),('What happened at rho=.95?',None),
        ('Were historically missed active coefficients recovered?',None),('Did NC outperform unrestricted IND on them?',None),
        ('Where did missed edges rank?',None),('How many did escape-2 capture?',None),
        ('Did HOYW corroborate independent candidates?',None),('Did Gram repair materially alter the solve?',None),
        ('How poorly conditioned was the corrected Gram?',None),('How well was B/TRF recovered?',['Theta_B_RMSE','B_RMSE','B_relative_error','H_u_NRMSE']),
        ('How well was corrected Q recovered?',['Q_RMSE','Q_relative_error','Q_corrected_negative_diag_count','Q_floor_count']),
        ('How good was AONLY spectral GC?',['GC_AONLY_NRMSE','GC_AONLY_AUPRC']),
        ('How good was END_TO_END GC?',['GC_ENDTOEND_NRMSE','GC_ENDTOEND_AUPRC']),
        ('What false-positive GC appeared?',['AONLY_FP_GC_ENERGY_MEAN','AONLY_FP_GC_ENERGY_Q95','ENDTOEND_FP_GC_ENERGY_MEAN','ENDTOEND_FP_GC_ENERGY_Q95']),
        ('Was NC cheap relative to historical EM?',None),('Did observed likelihood support NC candidates?',None),
        ('Where was the information lost?',None),('Should NC be a future independent candidate layer?',None),
        ('Is Cadzow/system identification necessary?',None),('What is the next experiment?',None)]
    for index,(question,metrics) in enumerate(questions,1):
        lines.append(f'\n## {index}. {question}')
        if metrics:
            lines.append(table(summary,ids+metrics)); continue
        if index in (1,2,3,4):
            if not values:
                lines.append('Not yet assessed.'); continue
            if index==1:
                lines.append(f"Minimum rank(C): {min(v['projection']['row']['rank_C'] for v in values)}; maximum information condition number: {max(v['projection']['row']['cond_CtRinvC'] for v in values):.6g}.")
            elif index==2:
                lines.append(f"Maximum ||WC-I||_F: {max(v['projection']['row']['WC_identity_error'] for v in values):.6g}.")
            elif index==3:
                lines.append(f"Median empirical covariance relative error: {np.median([v['proxy_noise']['row']['proxy_noise_cov_relative_error'] for v in values]):.6g}. Gaussian finite-sample RMS bounds and individual cases are in proxy_noise_validation.csv.")
            else:
                lines.append(f"Whiteness implementation checks passed in {sum(v['proxy_noise']['row']['white_noise_check_pass'] for v in values)}/{len(values)} observed cases. Lags 1–10 and their sampling bounds are retained; these are implementation checks, not edge hypothesis tests.")
        elif index==5:
            p=root/'stage_1_validation'/'controlled_validation.json'; lines.append(p.read_text() if p.exists() else 'Controlled qualification has not yet completed.')
            lines.append('This is a check against direct least squares, not an expectation that finite-sample oracle coefficients equal generating truth exactly.')
        elif index in (9,10):
            f=support[support.aggregation_level=='SCOPE_RHO'] if not support.empty else support
            lines.append(table(f,ids+['pooled_recall','minimum_network_recall','support_precision']))
        elif index==11:
            f=support[(support.aggregation_level=='NETWORK_RHO')&(support.network_seed==370102)] if not support.empty else support
            lines.append(table(f,ids+['network_seed','pooled_recall']))
        elif index==12:
            lines.append(table(summary[summary.rho_u==.95] if not summary.empty else summary,ids+['A_active_RMSE','A_norm_AUPRC','MISSED_ACTIVE_LAG_VECTOR_RMSE','MISSED_ACTIVE_RANK_MEAN']))
        elif index in (13,14,15,17):
            f=missing[missing.aggregation_level=='SCOPE_RHO'] if not missing.empty else missing
            lines.append(table(f,ids+['n_missed','MISSED_ACTIVE_LAG_VECTOR_RMSE','MISSED_ACTIVE_NORM_RATIO','MISSED_ACTIVE_RANK_MEAN','MISSED_ACTIVE_RANK_MEDIAN','MISSED_ACTIVE_IN_TOP_K_FRACTION']))
        elif index==16:
            f=escape[escape.aggregation_level=='SCOPE_RHO'] if not escape.empty else escape
            lines.append(table(f,['scope','rho_u','n_missed','n_missed_captured','NC_ESCAPE2_MISSED_ACTIVE_RESCUE_RATE','NC_ESCAPE2_ACTIVE_COUNT','NC_ESCAPE2_NULL_COUNT']))
        elif index in (18,19):
            if values:
                fields=['negative_eigenvalue_count','n_floored_eigenvalues','relative_frobenius_repair','raw_condition_number','post_condition_number','CORRECTED_GRAM_GEOMETRY_WEAK']
                f=pd.DataFrame([dict(v['meta'],**{k:v['fits'][NC]['row'][k] for k in fields}) for v in values])
                lines.append(table(f,['scope','network_seed','replicate','rho_u',*fields]))
            else:
                lines.append('Not yet assessed.')
        elif index==25:
            if values:
                f=pd.DataFrame([v['runtime'] for v in values]); lines.append(table(f,['scope','network_seed','replicate','rho_u','total_NC_runtime','HOYW_runtime','historical_EM_runtime','runtime_ratio_NC_to_EM','evaluation_wall_seconds','total_case_wall_seconds']))
            else:
                lines.append('Not yet assessed.')
            lines.append('Core estimation and shared projection costs are separated from spectral/report evaluation and optional profile costs. Reused historical fit wall time is contextual, not charged as new work.')
        elif index==26:
            p=root/'profile_opening.json'; lines.append(p.read_text() if p.exists() else 'Profiles have not opened.')
            lines.append(json.dumps(decision['profile_summary'],indent=2))
            lines.append('A zero gain is not labeled a flat likelihood when the bounded optimization failed or the profile was unopened. Conditional fixed-nuisance evidence does not establish calibrated significance or a unique failure cause.')
        elif index==27:
            f=pd.DataFrame(decision['localization'])
            lines.append(table(f,['scope','network_seed','replicate','rho_u','target','source','oracle_rank','NC_rank','HOYW_rank','IND_rank','profile_delta_loglik','localization']))
            lines.append('FINITE_SAMPLE_VARX_IDENTIFIABILITY_LIMIT is an estimator-specific oracle localization label, not an extra primary diagnosis or a general impossibility theorem. Unprofiled cases remain explicitly unassessed for observed-likelihood weakness.')
        elif index==28:
            lines.append('INDEPENDENT_EDGE_IDENTIFIER_VALIDATED: '+str(decision['edge_identification_success']))
            lines.append('Full production-estimator success: '+decision['full_estimator_success']+'. No support integration is implemented in 38I.')
        elif index==29:
            lines.append('Necessity is not established by this experiment. No Cadzow or new system-identification optimization is implemented. First interpret the frozen NC/HOYW, Gram geometry and matched-oracle evidence.')
        else:
            lines.append(decision['next_pipeline_step'])
    lines.append('\n## Frozen decisions\n\n'+json.dumps({k:v for k,v in decision.items() if k!='localization'},indent=2))
    (root/'scientific_report.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')


def figures(root,summary,support,missing,escape,edges,profiles,values):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=root/'plots'; folder.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout(); fig.savefig(folder/(name+'.png'),dpi=130); plt.close(fig)
    def method_plot(name,frame,metric):
        fig,axes=plt.subplots(2,2,figsize=(11,7))
        for ax,(scope,rho) in zip(axes.ravel(),[(s,r) for s in ('DEV','CONF') for r in (0.,.95)]):
            if not frame.empty and metric in frame:
                f=frame[(frame.scope==scope)&(frame.rho_u==rho)].set_index('method')
                x=np.arange(len(ALL_METHODS)); y=[f.loc[m,metric] if m in f.index else np.nan for m in ALL_METHODS]
                ax.bar(x,y); ax.set_xticks(x,[ALIASES[m] for m in ALL_METHODS],rotation=20)
                finite=np.asarray(y,float); finite=finite[np.isfinite(finite)&(finite>0)]
                if len(finite)>1 and finite.max()/finite.min()>100:
                    ax.set_yscale('symlog',linthresh=max(float(finite.min())/2,1e-8))
            ax.set_title(f'{scope}, rho={rho}'); ax.set_ylabel(metric)
        save(fig,name)
    for name,column in [('A_active_RMSE_methods','A_active_RMSE'),('A_zero_RMSE_methods','A_zero_RMSE'),
        ('A_AUPRC_methods','A_norm_AUPRC'),('A_AUROC_methods','A_norm_AUROC'),
        ('GC_AONLY_NRMSE_methods','GC_AONLY_NRMSE'),('GC_AONLY_AUPRC_methods','GC_AONLY_AUPRC'),('Q_RMSE_methods','Q_RMSE')]:
        method_plot(name,summary,column)
    f=support[support.aggregation_level=='SCOPE_RHO'] if not support.empty else support
    method_plot('support_recall_methods',f,'pooled_recall'); method_plot('minimum_network_recall_methods',f,'minimum_network_recall')
    f=missing[missing.aggregation_level=='SCOPE_RHO'] if not missing.empty else missing
    method_plot('missed_active_RMSE_methods',f,'MISSED_ACTIVE_LAG_VECTOR_RMSE')
    fig,ax=plt.subplots(figsize=(6,5))
    if values:
        theoretical=np.concatenate([np.diag(v['projection']['V']) for v in values]); empirical=np.concatenate([np.diag(v['proxy_noise']['empirical_covariance']) for v in values])
        ax.scatter(theoretical,empirical,s=9,alpha=.4); lo,hi=min(theoretical.min(),empirical.min()),max(theoretical.max(),empirical.max()); ax.plot([lo,hi],[lo,hi],'--',color='grey')
    ax.set_xlabel('theoretical proxy variance'); ax.set_ylabel('empirical proxy variance'); save(fig,'proxy_noise_empirical_vs_theory')
    fig,ax=plt.subplots(figsize=(7,4))
    for v in values:
        ax.plot(v['fits'][NC]['raw_eigenvalues'],alpha=.3)
    ax.axhline(0,color='grey',linestyle='--'); ax.set_xlabel('sorted eigenvalue index'); ax.set_ylabel('raw corrected Gram eigenvalue'); save(fig,'corrected_gram_eigenvalues')
    fig,ax=plt.subplots(figsize=(7,4))
    for rho,marker in ((0.,'o'),(.95,'x')):
        f=[v for v in values if v['meta']['rho_u']==rho]
        if f:
            ax.scatter([v['meta']['network_seed'] for v in f],[v['fits'][NC]['row']['raw_condition_number'] for v in f],marker=marker,label=f'raw rho={rho}')
            ax.scatter([v['meta']['network_seed'] for v in f],[v['fits'][NC]['row']['post_condition_number'] for v in f],marker=marker,facecolors='none' if marker=='o' else None,label=f'after fixed floor rho={rho}')
    ax.set_yscale('log'); ax.ticklabel_format(axis='x',useOffset=False,style='plain')
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
    ax.set_xlabel('network seed'); ax.set_ylabel('Gram condition number'); save(fig,'corrected_gram_condition_by_network')
    missed=edges[edges.true_active&~edges.selected_38f] if not edges.empty else edges
    for name,rank in [('missed_active_group_norm_methods',False),('missed_active_rank_methods',True)]:
        fig,ax=plt.subplots(figsize=(max(8,min(18,len(missed)*.25)),5))
        if not missed.empty:
            f=missed.reset_index(drop=True); x=np.arange(len(f)); methods=(ORACLE,NAIVE,NC,HOYW) if rank else ALL_METHODS
            if not rank:
                ax.plot(x,f.true_group_norm,'kd',label='true',markersize=4)
            for method in methods:
                alias=ALIASES[method]; ax.plot(x,f[alias+('_rank' if rank else '_group_norm')],'.',label=alias)
            if rank:
                ax.set_ylim(19.5,.5)
            else:
                positive=f[[ALIASES[m]+'_group_norm' for m in methods]].to_numpy().ravel(); positive=positive[np.isfinite(positive)&(positive>0)]
                if len(positive) and positive.max()/positive.min()>100:
                    ax.set_yscale('symlog',linthresh=1e-4)
            ax.legend(ncol=4,fontsize=8)
        ax.set_xlabel('historically missed active edge instance'); ax.set_ylabel('within-target rank (1 strongest)' if rank else 'lag-vector norm'); save(fig,name)
    for name,xcol in [('NC_vs_naive_edge_scores','NAIVE_group_norm'),('NC_vs_oracle_edge_scores','ORACLE_group_norm')]:
        fig,ax=plt.subplots(figsize=(6,5))
        if not edges.empty:
            for active,f in edges.groupby('true_active'):
                ax.scatter(f[xcol],f.NC_group_norm,s=5,alpha=.3,label='active' if active else 'null')
            ax.legend()
        ax.set_xlabel(xcol); ax.set_ylabel('NC group norm'); save(fig,name)
    fig,ax=plt.subplots(figsize=(7,4))
    if not escape.empty:
        f=escape[escape.aggregation_level=='NETWORK_RHO']
        for (scope,rho),g in f.groupby(['scope','rho_u']):
            ax.scatter(g.network_seed,g.NC_ESCAPE2_MISSED_ACTIVE_RESCUE_RATE,label=f'{scope}, rho={rho}')
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    ax.set_ylim(0,1.02); ax.ticklabel_format(axis='x',useOffset=False,style='plain'); ax.set_xlabel('network seed'); ax.set_ylabel('escape-2 missed-edge rescue rate'); save(fig,'NC_escape2_by_network')
    fig,ax=plt.subplots(figsize=(6,5))
    if not profiles.empty:
        for active,f in profiles.groupby('true_active'):
            y=f.profile_delta_loglik.to_numpy(float); y=y[np.isfinite(y)]
            if len(y):
                ax.scatter(np.full(len(y),1 if active else 0),y,s=12,alpha=.5,label='active' if active else 'null')
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    ax.set_xticks([0,1],['null','active']); ax.set_ylabel('profile delta log likelihood (diagnostic only)'); save(fig,'profile_delta_loglik_active_vs_null')
    fig,ax=plt.subplots(figsize=(6,5))
    if not profiles.empty:
        for active,f in profiles.groupby('true_active'):
            ax.scatter(f.NC_group_norm,f.profile_delta_loglik,s=12,alpha=.5,label='active' if active else 'null')
        ax.legend()
    ax.set_xlabel('independent NC edge norm'); ax.set_ylabel('profile delta log likelihood'); save(fig,'profile_delta_loglik_vs_NC_score')
    fig,ax=plt.subplots(figsize=(7,4))
    if values:
        r=pd.DataFrame([v['runtime'] for v in values]); y=[r.total_NC_runtime.mean(),r.HOYW_runtime.mean(),r.historical_EM_runtime.mean()]
        ax.bar(['NC core + projection','HOYW core + projection','historical hard-GP EM'],y); ax.set_yscale('log')
    ax.set_ylabel('seconds (log scale; evaluation separately recorded)'); save(fig,'runtime_comparison')
