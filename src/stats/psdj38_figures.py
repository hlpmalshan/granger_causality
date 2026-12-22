"""38J covariance/edge diagnostics and forty explicit scientific answers."""
from src.utils.psdj38_environment import configure
configure()
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.stats.psdj38_support import *


def save_figures(root,values,summary,decompositions,selected):
    folder=root/'plots'; folder.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame([f['row'] for v in values for f in v['fits'].values()])
    totals=pd.DataFrame([r for r in summary if r['aggregation_level']=='SCOPE'])
    edges=pd.DataFrame([e for v in values for e in v['edges']]); decomp=pd.DataFrame([r for d in decompositions for r in d['rows']])
    order=list(REFERENCES)+list(METHODS)
    def finish(fig,name):
        fig.tight_layout(); fig.savefig(folder/name,dpi=150); plt.close(fig)
    def blank(ax):
        ax.text(.5,.5,'UNASSESSED — phase not run',ha='center',va='center',transform=ax.transAxes)
    def bars(source,column,name,title,log=False):
        fig,ax=plt.subplots(figsize=(11,5))
        if source.empty or column not in source:
            blank(ax)
        else:
            groups=source.groupby(['scope','method'])[column].mean().unstack(0).reindex(order).dropna(how='all')
            if groups.empty:
                blank(ax)
            else:
                groups.index=[ALIASES.get(m,m) for m in groups.index]; groups.plot.bar(ax=ax,rot=35)
                if log:
                    ax.set_yscale('symlog',linthresh=1e-4)
        ax.set(title=title,ylabel=column,xlabel='Method / independently reported scope'); finish(fig,name)
    mappings=[('A_active_RMSE','A_active_RMSE_methods.png','Active A recovery',True),
        ('A_zero_RMSE','A_zero_RMSE_methods.png','Null A recovery',True),
        ('A_norm_AUPRC','A_AUPRC_methods.png','Raw coefficient-norm discrimination',False),
        ('pooled_recall','support_recall_methods.png','Count-pooled fixed-cardinality recall',False),
        ('MISSED_ACTIVE_RANK_MEDIAN','missed_active_rank_methods.png','Pooled historically missed-edge median rank',False),
        ('ESCAPE2_MISSED_ACTIVE_RESCUE_RATE','escape2_rescue_methods.png','Truth-free TOP2 excluded: missed-edge rescue',False),
        ('GC_AONLY_AUPRC','GC_AONLY_AUPRC_methods.png','AONLY transfer-GC discrimination (raw unstable A flagged in CSV)',False),
        ('GC_AONLY_NRMSE','GC_AONLY_NRMSE_methods.png','AONLY spectral-GC error',True)]
    for column,name,title,log in mappings:
        bars(totals,column,name,title,log)
    bars(frame,'raw_latent_negative_eig_count','negative_eigenvalue_count.png','Negative whitened latent directions')
    bars(frame,'post_latent_condition_number','condition_number_methods.png','Whitened latent covariance condition',True)
    fig,axes=plt.subplots(4,2,figsize=(13,14)); representative=[(n,rho) for n in (370100,370102) for rho in (0.,.95)]
    for (n,rho),axpair in zip(representative,axes):
        candidates=[v for v in values if v['meta']['scope']=='DEV' and v['meta']['network_seed']==n and v['meta']['replicate']==0 and v['meta']['rho_u']==rho]
        if not candidates:
            for ax in axpair:
                blank(ax)
        else:
            v=candidates[0]; raw=np.linalg.eigvalsh(v['shared']['H_raw'])
            axpair[0].plot(raw,label='Raw latent'); axpair[0].axhline(0,color='k',lw=.6)
            for method in METHODS:
                eigen=v['fits'][method].get('post_eigenvalues')
                if eigen is not None:
                    axpair[1].plot(eigen,label=ALIASES[method])
            axpair[1].set_yscale('log'); axpair[1].legend(fontsize=7)
        axpair[0].set(title=f'{n}, r0, rho_u={rho}: signed raw',xlabel='Ascending eigenvalue',ylabel='Whitened latent eigenvalue')
        axpair[1].set(title='Positive stabilized eigenvalues',xlabel='Ascending eigenvalue')
    finish(fig,'raw_vs_shrunk_eigenvalues.png')
    fig,ax=plt.subplots(figsize=(12,5))
    if frame.empty:
        blank(ax)
    else:
        new=frame[frame.method.isin(METHODS)]
        for method,part in new.groupby('method'):
            ax.plot(np.arange(len(part)),part.shrinkage_rho,'o-',label=ALIASES[method],ms=3)
        ax.legend(); ax.set_ylim(-.03,1.03)
    ax.set(title='Formula or blocked-CV shrinkage by dataset',xlabel='Dataset in saved order',ylabel='rho'); finish(fig,'shrinkage_rho_by_dataset.png')
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for method,ax in zip((ISO,DIAG),axes):
        count=0
        for v in values:
            cv=v['fits'].get(method,{}).get('cv')
            if cv is None:
                continue
            cvrows=[r for r in cv['summary'] if r['globally_admissible']]
            ax.plot([r['rho'] for r in cvrows],[r['mean_loss'] for r in cvrows],alpha=.35,lw=.8)
            if np.isfinite(cv['rho']):
                ax.axvline(cv['rho'],alpha=.15)
            count+=1
        if not count:
            blank(ax)
        ax.set(title=method+' (admissible only)',xlabel='rho',ylabel='Normalized held-out covariance loss')
    finish(fig,'cv_loss_curves.png')
    fig,ax=plt.subplots(figsize=(14,6))
    missed=edges[(edges.true_active)&(~edges.selected_38f)] if not edges.empty else edges
    aliases=['ORACLE','NAIVE','RAW_NC','PSD','OAS','RBLW','BCV_ISO','BCV_DIAG','IND','38F']
    if missed.empty:
        blank(ax)
    else:
        ax.plot(np.arange(len(missed)),missed.true_group_norm,'k-',label='Truth',lw=2)
        for alias in aliases:
            if alias+'_group_norm' in missed:
                ax.plot(np.arange(len(missed)),missed[alias+'_group_norm'],'.',label=alias,ms=4)
        ax.set_yscale('symlog',linthresh=.01); ax.legend(fontsize=7,ncol=4)
    ax.set(title='Every historical missed-active edge instance',xlabel='Edge-instance row in missed_active_summary.csv',ylabel='Five-lag coefficient norm')
    finish(fig,'missed_active_norm_methods.png')
    fig,ax=plt.subplots(figsize=(10,6))
    if missed.empty:
        blank(ax)
    else:
        for alias in aliases:
            if alias+'_rank' in missed:
                ax.scatter(missed[alias+'_rank'],missed[alias+'_group_norm']/missed.true_group_norm,label=alias,s=13,alpha=.65)
        ax.axhline(1,color='k',lw=.7); ax.set_yscale('symlog',linthresh=.05); ax.legend(fontsize=7,ncol=3)
    ax.set(title='Historical missed edges: rank versus physical magnitude',xlabel='Within-target rank (1 strongest)',ylabel='Estimated / true group norm'); finish(fig,'missed_active_rank_vs_magnitude.png')
    alias=ALIASES[selected]
    for comparator,name in (('RAW_NC','NC_raw_vs_shrunk_edge_scores.png'),('NAIVE','naive_vs_shrunk_edge_scores.png'),('ORACLE','oracle_vs_shrunk_edge_scores.png')):
        fig,ax=plt.subplots(figsize=(7,6)); part=edges.dropna(subset=[alias+'_group_norm']) if alias+'_group_norm' in edges else pd.DataFrame()
        if part.empty:
            blank(ax)
        else:
            for active,label in ((False,'Null'),(True,'Active')):
                q=part[part.true_active==active]; ax.scatter(q[comparator+'_group_norm'],q[alias+'_group_norm'],s=5,alpha=.3,label=label)
            ax.set_xscale('symlog',linthresh=.01); ax.set_yscale('symlog',linthresh=.01); ax.legend()
        ax.set(title=selected+' versus '+comparator,xlabel=comparator+' group norm',ylabel=alias+' group norm'); finish(fig,name)
    for column,name in (('A_norm_AUPRC','diagnostic_decomposition_AUPRC.png'),('MISSED_ACTIVE_RANK_MEDIAN','diagnostic_decomposition_missed_rank.png')):
        fig,ax=plt.subplots(figsize=(11,5))
        if decomp.empty:
            blank(ax)
        else:
            decomp.groupby('method')[column].mean().plot.bar(ax=ax,rot=20)
        ax.set(title='DEV synthetic-only denominator/cross-moment decomposition',ylabel=column); finish(fig,name)
    fig,ax=plt.subplots(figsize=(11,5))
    if frame.empty:
        blank(ax)
    else:
        part=frame[frame.method.isin(METHODS)]
        if len(part):
            part.groupby('method').total_method_runtime.mean().rename(index=ALIASES).plot.bar(ax=ax,rot=25)
        em=[v['runtime']['historical_EM_runtime'] for v in values]
        if em:
            ax.axhline(np.mean(em),color='k',ls='--',label='Historical 38F EM'); ax.legend()
        ax.set_yscale('log')
    ax.set(title='Estimation time; spectral evaluation and profiles reported separately',ylabel='Seconds'); finish(fig,'runtime_comparison.png')


QUESTIONS=[
 'Did the validated 38I projection remain unchanged?', 'Did residualization against TRF inputs behave correctly?',
 'Did whitening convert known measurement noise to identity?', 'How many negative directions existed?',
 'Did nearest PSD alone remove coefficient explosion?', 'What rho did OAS choose?', 'What rho did RBLW choose?',
 'What rho did blocked CV choose?', 'Did BCV rho differ between input persistence settings?',
 'Did network 370102 require stronger shrinkage?', 'Did OAS/RBLW require extra PSD repair?',
 'Did BCV-ISO satisfy full-data geometry?', 'Did BCV-DIAG outperform ISO?',
 'Were coefficient magnitudes returned to plausible values?', 'Did active A RMSE improve over naive?',
 'Did zero A RMSE improve over naive?', 'Did AUPRC improve over naive?', 'Did fixed-K recall improve?',
 'Did minimum-network recall improve?', 'What happened to historically missed edges?',
 'Did missed-edge median rank improve?', 'Did missed-edge RMSE improve?', 'Did escape-2 rescue at least half?',
 'Did 370102 improve?', 'Was performance useful at rho=.95?', 'Was B/TRF recovery preserved?',
 'Did AONLY GC improve?', 'What happened to AONLY FP-GC Q95?', 'Was true Gram / observed cross near oracle?',
 'Was shrunk Gram / true cross near oracle?', 'Is denominator covariance still the main bottleneck?',
 'Is observed cross moment the next bottleneck?', 'Did cross-replicate diagnostics support this?',
 'Did likelihood profiles open?', 'Did profiles support stabilized candidates?', 'Is this useful for candidate generation?',
 'Is this useful as a standalone point estimator?', 'Is integration with 38F justified?',
 'Is structured Toeplitz/Cadzow covariance still necessary?', 'What should 38K test?']


def report(root,cfg,decision,values,summary,profiles):
    dev=decision.get('development') or {}; method=decision['selected_method'] or ISO
    row=dev.get('summary',{}).get(method,{}); naive=dev.get('summary',{}).get(NAIVE,{})
    assessed=bool(row and naive); unavailable='Unassessed: development or required phase is incomplete.'
    def compare(field):
        return f'DEV diagnostic reference {method}: {row.get(field)}; NAIVE: {naive.get(field)}.' if assessed else unavailable
    frame=pd.DataFrame([f['row'] for v in values for f in v['fits'].values()]); new=frame[frame.method.isin(METHODS)] if not frame.empty else frame
    def table(frame,fields,groups):
        fields=[f for f in fields if f in frame]
        if frame.empty or not fields:
            return unavailable
        return '```text\n'+frame.groupby(groups)[fields].mean().to_string()+'\n```'
    geometry=[v['shared']['row'] for v in values]
    identity='Unassessed.' if not values else 'Passed on all completed cases: '+str(all(v['implementation_valid'] for v in values))
    conditional=table(new,['raw_latent_negative_eig_count','post_latent_condition_number','psd_repair_used','A_abs_max'],['scope','method'])
    shrink=table(new,['shrinkage_rho','psd_repair_used','relative_frobenius_repair'],['scope','method'])
    rho=table(new,['shrinkage_rho'],['scope','rho_u','method'])
    network=table(new,['shrinkage_rho','A_norm_AUPRC','support_recall','MISSED_ACTIVE_RANK_MEDIAN'],['scope','network_seed','method'])
    secondary=table(frame,['B_RMSE','Theta_B_RMSE','B_lag_curve_NRMSE','H_u_NRMSE'],['scope','method'])
    location=decision['primary_bottleneck']; dtext=json.dumps(location,indent=2)
    answers=[identity,
        str(max(r['residualization_relative_error'] for r in geometry)) if geometry else unavailable,
        str(max(r['whitening_identity_error'] for r in geometry)) if geometry else unavailable,
        conditional,conditional,shrink,shrink,shrink,rho,network,shrink,conditional,
        'Frozen development ranking: '+str(dev.get('ranking','unassessed')),
        conditional+'\nTechnical RMSE<=1 excludes explosions; it alone does not establish physical accuracy.',
        compare('A_active_RMSE'),compare('A_zero_RMSE'),compare('A_norm_AUPRC'),compare('pooled_recall'),
        compare('minimum_network_recall'),'All original instances and estimates are in missed_active_summary.csv.',
        compare('MISSED_ACTIVE_RANK_MEDIAN'),compare('MISSED_ACTIVE_LAG_VECTOR_RMSE'),compare('ESCAPE2_MISSED_ACTIVE_RESCUE_RATE'),
        network,rho+'\n'+table(frame,['A_norm_AUPRC','support_recall','MISSED_ACTIVE_RANK_MEDIAN'],['scope','rho_u','method']),
        secondary,compare('GC_AONLY_AUPRC'),compare('AONLY_FP_GC_ENERGY_Q95'),
        '```json\n'+dtext+'\n```','```json\n'+dtext+'\n```',location['label'],location['label'],
        'Not run: optional cross-replicate benchmark was disabled prospectively.',
        str(json.loads((root/'profile_opening.json').read_text()).get('opened')) if (root/'profile_opening.json').exists() else 'Unassessed.',
        str(decision['profile_supports_candidates']) if profiles else 'Unassessed: no completed profiles.',
        str(decision['independent_edge_identifier_success']),str(decision['full_point_estimator_success']),
        'No integration is performed in 38J. Later integration is conditional on independent validation.',
        'Structure is the specified next diagnostic if ordinary shrinkage gives no useful edge value; this experiment cannot prove necessity.',
        decision['next_experiment']]
    lines=['# Experiment 38J scientific report',
        f'Execution: {decision["execution_status"]}. Primary diagnosis: {decision["primary_diagnosis"]}.',
        f'Selected production method: {decision["selected_method"]}. Diagnostic reference when none passes: NC_BCV_ISO (not a selected winner).',
        'Independent edge identifier and standalone point-estimator gates are separate. SCALE_READY=false. No support transfer or EM refit.',
        'OAS/RBLW use the exact finite-dimensional formulas in [Chen et al.](https://arxiv.org/abs/0907.4698); dependent lag vectors do not satisfy their i.i.d. assumptions. Fold SE is descriptive, not an independent-sample confidence interval.',
        'All new fits use t=10..999, N=990; historical IND/38F used 999 transitions. Q is diagnostic and AONLY uses true Q. Raw unstable A is retained for ranking and flagged; algebraic GC on unstable A cannot be a final stationary GC estimator.',
        'Sample-fitted TRF residualization has finite-sample projection error; subtracting D follows the frozen protocol and is not an exact finite-N unbiasedness assertion. No extra degrees-of-freedom correction is introduced.',
        'The condition bound applies to the noise-whitened latent Schur covariance. Original-coordinate and full-Gram conditions are reported separately.',
        'Development scalar recovery is averaged over matched datasets. Missed-edge quantities and support counts are pooled by edge instance. Network seed defines the scientific cluster; observation replicates are repeated measurements.',
        'All raw matrices, cross moments, CV grids and coefficients are retained in checksummed case artifacts. Condition sensitivity is development-only and excluded from selection.']
    for i,(question,answer) in enumerate(zip(QUESTIONS,answers),1):
        lines.extend([f'## {i}. {question}',str(answer)])
    lines.extend(['## Detailed paired comparisons',pd.DataFrame(summary).to_csv(index=False)])
    path=root/'scientific_report.md'; temp=path.with_suffix('.pending.md'); temp.write_text('\n\n'.join(lines)+'\n',encoding='utf8')
    from src.utils.gp_nonvar_io import _commit
    _commit(temp,path)
