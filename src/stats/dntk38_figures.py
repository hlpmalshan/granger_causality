"""38K mechanism figures and explicit answers, including unassessed phases."""
from src.utils.dntk38_environment import configure
configure()
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.stats.dntk38_support import *


def save_figures(root,values,posteriors,summaries,gaps):
    folder=root/'plots'; folder.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame([r for r in summaries if r['aggregation_level']=='SCOPE'])
    edges=pd.DataFrame([r for v in values for r in v['edges'] if r['historically_missed_38F']])
    pressure=pd.DataFrame([r for p in posteriors for r in p['pressure'] if r['historically_missed_38F'] and r['reference_vector']=='PRESSURE_AT_ZERO'])
    ids=['network_seed','replicate','rho_u','target','source']
    def blank(ax):
        ax.text(.5,.5,'UNASSESSED — required phase not run',ha='center',va='center',transform=ax.transAxes)
    def finish(fig,name):
        fig.tight_layout(); fig.savefig(folder/name,dpi=150); plt.close(fig)
    def bars(column,name,title):
        fig,ax=plt.subplots(figsize=(12,5))
        if frame.empty:
            blank(ax)
        else:
            data=frame.pivot(index='method',columns='posterior_regime',values=column).reindex([*METHODS,*REFERENCES])
            data.plot.bar(ax=ax,rot=30)
        ax.set(title=title,ylabel=column,xlabel='M-step / repeated saved reference'); finish(fig,name)
    for col,name,title in [
        ('fixedK_pooled_recall','matchedK_recall_by_method.png','Exact TOP-K audit of MATCHED_K coefficient estimates'),
        ('A_norm_AUPRC','AUPRC_by_method_and_posterior.png','Raw coefficient-norm discrimination under frozen posteriors'),
        ('MISSED_ACTIVE_TOPK_FRACTION','missed_edge_topK_fraction.png','Historical missed-active fraction in fixed-K audit'),
        ('MISSED_ACTIVE_RANK_MEDIAN','missed_edge_median_rank.png','Pooled historical missed-edge median rank'),
        ('MISSED_ACTIVE_NORM_RATIO','missed_edge_norm_ratio.png','Historical missed-edge estimated / true magnitude'),
        ('GC_AONLY_AUPRC','GC_AONLY_AUPRC_by_method.png','AONLY GC: true Q, raw unprojected A'),
        ('AONLY_FP_GC_ENERGY_Q95','FP_GC_Q95_by_method.png','Null-edge transfer-GC Q95, AONLY')]:
        bars(col,name,title)
    fig,ax=plt.subplots(figsize=(7,6))
    paired=pd.DataFrame()
    if not pressure.empty:
        paired=pressure.pivot(index=ids,columns='posterior_regime',values='pressure_percentile')
    if paired.empty or not {TRUE_POST,IND_POST}.issubset(paired):
        blank(ax)
    else:
        ax.scatter(paired[TRUE_POST],paired[IND_POST],s=25,alpha=.7); ax.plot([0,1],[0,1],'k--',lw=.7)
        ax.set_xlim(-.03,1.03); ax.set_ylim(-.03,1.03)
    ax.set(title='Missed-edge zero-reference Dantzig pressure',xlabel='TRUE_POST pressure percentile',ylabel='IND_POST pressure percentile')
    finish(fig,'truepost_vs_indpost_pressure_rank.png')
    fig,ax=plt.subplots(figsize=(13,5))
    if paired.empty:
        blank(ax)
    else:
        for reg in REGIMES:
            if reg in paired:
                ax.plot(np.arange(len(paired)),paired[reg],'.-',ms=4,lw=.6,label=reg)
        ax.legend(); ax.set_ylim(-.03,1.03)
    ax.set(title='Every historical missed-edge instance: pressure across fixed posteriors',xlabel='Paired edge instance',ylabel='PRESSURE_AT_ZERO percentile')
    finish(fig,'missed_edge_pressure_percentile.png')
    for lasso,dantzig,name in ((GLASSO,GDANTZIG,'group_lasso_vs_group_dantzig.png'),(LASSO,DANTZIG,'lasso_vs_dantzig.png')):
        fig,ax=plt.subplots(figsize=(7,6))
        part=edges[edges.posterior_regime==IND_POST] if not edges.empty else edges
        table=part.pivot(index=ids,columns='method',values='coefficient_rank') if not part.empty else pd.DataFrame()
        if table.empty or not {lasso,dantzig}.issubset(table):
            blank(ax)
        else:
            ax.scatter(table[lasso],table[dantzig],s=25,alpha=.7); ax.plot([1,19],[1,19],'k--',lw=.7)
        ax.set(title='IND_POST: same sufficient statistics, raw coefficient ranks',xlabel=lasso+' missed-edge rank',ylabel=dantzig+' missed-edge rank')
        finish(fig,name)
    fig,ax=plt.subplots(figsize=(11,5)); gap=pd.DataFrame(gaps)
    if gap.empty:
        blank(ax)
    else:
        part=gap[gap.aggregation_level=='SCOPE'].set_index('method')
        part[['A_norm_AUPRC_TRUE_minus_IND','fixedK_pooled_recall_TRUE_minus_IND','MISSED_ACTIVE_TOPK_FRACTION_TRUE_minus_IND']].plot.bar(ax=ax,rot=25)
        ax.axhline(0,color='k',lw=.7)
    ax.set(title='Literal TRUE_POST − IND_POST gap (larger-is-better metrics)',ylabel='Performance difference'); finish(fig,'posterior_gap_by_method.png')


QUESTIONS=[
 'Were historical posterior moments reproduced correctly?', 'Did nuisance profiling reproduce the full unpenalized solve?',
 'Were all Dantzig programs feasible?', 'Did standardization improve conditioning?',
 'How did PM_OLS perform under TRUE_POST?', 'How did Lasso perform under TRUE_POST?', 'How did Dantzig perform under TRUE_POST?',
 'Did group Dantzig outperform entrywise Dantzig?', 'Did all methods recover missed edges under TRUE_POST?',
 'What were TRUE_POST missed-edge pressure ranks?', 'What happened to pressures under IND_POST?', 'What happened under POST_38F?',
 'Did IND_POST group Dantzig recover more missed edges than group Lasso?', 'Was missed Top-K gain at least .15?',
 'Did median missed-edge rank improve by at least3?', 'Was global fixed-K recall preserved?', 'Was AUPRC preserved?',
 'Did zero-edge RMSE worsen?', 'Did false-positive GC worsen?', 'Was TRF/B recovery preserved?',
 'Did group structure help?', 'Did raw Dantzig estimates remain stable?', 'Does loss occur before or during the M-step?',
 'Does IND posterior retain strong pressure for missed edges?', 'Is POST_38F more suppressive?',
 'Is full sparse Dantzig EM justified?', 'Is testing-theory work justified next?', 'Should the project focus on E-step suppression?']


def report(root,cfg,decision,values,posteriors,summaries):
    unavailable='Unassessed: the required production comparisons are incomplete.'
    rows=decision['summaries']; T,I=rows.get(TRUE_POST,{}),rows.get(IND_POST,{})
    g,l=I.get(GDANTZIG,{}),I.get(GLASSO,{})
    def show(value):
        return '```json\n'+json.dumps(value,indent=2)+'\n```' if value else unavailable
    def delta(field):
        return f'IND_POST group Dantzig − group Lasso: {g[field]-l[field]}; group Dantzig={g[field]}, group Lasso={l[field]}.' if g and l else unavailable
    diag=[p['info']['diagnostics'] for p in posteriors]
    if diag:
        replay=show({k:max(r[k] for r in diag) for k in ('historical_replay_error','historical_objective_error','direct_expected_quadratic_error','saved_smoothed_mean_replay_error')})
        profiling=show(dict(max_relative_profile_error=max(r['nuisance_profile_replay_error'] for p in posteriors for r in p['profiles'])))
        conditioning=show(dict(median_before=float(np.median([r['profiled_G_condition'] for p in posteriors for r in p['profiles']])),
            median_after=float(np.median([r['standardized_G_condition'] for p in posteriors for r in p['profiles']]))))
    else:
        replay=profiling=conditioning=unavailable
    solvers=[r for v in values for r in v['pathrows'] if r['method'] in DANTZIGS]
    feasibility=show(dict(n_returned=len(solvers),max_relative_violation=max(r['relative_constraint_violation'] for r in solvers),
        all_within_fixed_tolerance=all(r['relative_constraint_violation']<=1e-6 for r in solvers))) if solvers else unavailable
    flags=decision['flags']; gates=decision['method_gates']; pressure=decision['pressure_comparison']
    answers=[replay,profiling,feasibility,conditioning,show(T.get(OLS)),show({m:T.get(m) for m in (LASSO,GLASSO)}) if T else unavailable,
        show({m:T.get(m) for m in DANTZIGS}) if T else unavailable,show(decision['group_comparisons']),
        show({m:T[m]['MISSED_ACTIVE_TOPK_FRACTION'] for m in METHODS}) if T else unavailable,
        show(pressure),show(pressure),show(pressure),delta('MISSED_ACTIVE_TOPK_FRACTION'),delta('MISSED_ACTIVE_TOPK_FRACTION'),
        delta('MISSED_ACTIVE_RANK_MEDIAN'),show({m:gate['IND_POST_gate'] for m,gate in gates.items()}) if gates else unavailable,
        delta('A_norm_AUPRC'),delta('A_zero_RMSE'),delta('AONLY_FP_GC_ENERGY_Q95'),
        delta('B_RMSE')+'\n'+delta('Theta_B_RMSE')+'\n'+delta('H_u_NRMSE'),str(flags['GROUP_DANTZIG_ADDS_VALUE']) if decision['complete'] else unavailable,
        show({m:I[m]['all_raw_VARs_stable'] for m in DANTZIGS}) if I else unavailable,
        decision['primary_diagnosis'],show(pressure),show(pressure),str(decision['FULL_DANTZIG_EM_RECOMMENDED']),
        str(decision['LYU_INFERENCE_EXTENSION_WORTH_DERIVING'])+'; any inference extension requires a separate derivation.',decision['NEXT_EXPERIMENT']]
    lines=['# Experiment 38K scientific report',
        f'Execution: {decision["execution_status"]}. Primary diagnosis: {decision["primary_diagnosis"]}.',
        'This is a frozen-posterior mechanism diagnostic. No Dantzig EM, Q update, support transfer, statistical testing, likelihood profiles, confirmation networks or dimensional scaling are performed.',
        'Every method shares the identical saved complete posterior moments within a regime. Historical t=1..999 transitions and the companion initial-state convention are preserved. Products of posterior means are never substituted for posterior second moments.',
        'The replay compares the unregularized solve with the historical joint-regression routine at the same frozen Q and unpenalized nuisance assumptions. It does not claim equality to the final penalized ARD fit.',
        'IND_POST uses saved final IND parameters; POST_38F uses saved final hard-fit parameters. TRUE_POST is synthetic-only. The reused true-X moment comparator was trained on990 transitions in38I; it is not an exactly matched999-transition posterior fit.',
        'Primary scores are physical coefficient norms at the truth-free MATCHED_K path point. Actual solver support and exactly TOP-K audits are distinct. Path entry scores and threshold sensitivity are secondary diagnostics; no truth selects regularization or a winner.',
        'Pressure uses standardized reference coefficients S*c. PRESSURE_AT_ZERO is the common primary reference. Percentile1 is strongest; paired rank losses use the same historical missed-edge instances, not differences of unpaired medians.',
        'Scalar recovery is averaged over matched datasets. Support counts and missed edges are pooled; network seed is the scientific cluster and observation replicates are repeated measurements. No independent-network claim is made for18 datasets.',
        'Group Dantzig is a project-specific extension. The original Lyu–Kang–Li testing theory is not assumed to cover VARX5 with realistic C and known R.',
        'The SOCP uses an exact theta=OLS+tau*delta translation/scaling with unit residual-cone radii; returned feasibility is checked again in the original standardized equations. Only full-accuracy optimal status is accepted. Zero-boundary optima are analytic and explicitly marked.',
        'LP uses [SciPy HiGHS dual simplex](https://docs.scipy.org/doc/scipy/reference/optimize.linprog-highs-ds.html); group SOCP uses the pinned [Clarabel interface](https://clarabel.org/stable/python/getting_started_py/). No approximate solver fallback is used.',
        'Raw unstable estimates retain their scores and diagnostic algebraic AONLY GC but cannot be interpreted as final stationary spectral estimators. AONLY always uses true Q. Historical regime Q remains fixed.']
    for i,(q,a) in enumerate(zip(QUESTIONS,answers),1):
        lines.extend([f'## {i}. {q}',a])
    if (root/'group_resume_validation.json').exists():
        lines.append('Implementation-only Group Lasso resume: joint coefficient/KKT stopping uses the exact maximum active/inactive group-L2 violation at the frozen zero-group threshold. The 1e-7 requirement and existing100000 group iteration cap are preserved. All54 posterior replays and30 previously completed estimates remain unchanged. One previously accepted non-selected path point was requalified in a separate artifact with explicit user approval; its support sensitivity, path scores and selected estimate were verified unchanged. Extended convergence evidence is in extended_solver_convergence.csv and group_resume_validation.json. The earlier numerical stop is not scientific evidence against any estimator.')
    lines.extend(['## Detailed comparisons',pd.DataFrame(summaries).to_csv(index=False)])
    path=root/'scientific_report.md'; temporary=path.with_suffix('.pending.md'); temporary.write_text('\n\n'.join(lines)+'\n',encoding='utf8')
    from src.utils.gp_nonvar_io import _commit
    _commit(temporary,path)
