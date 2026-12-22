"""36EB tables, lightweight plots, implemented-map derivation and 36EC memo."""
import json
import numpy as np
import pandas as pd
from src.stats.center_geometry import summarize_metrics,VB
from src.stats.debiasing_operator_geometry import OLD,NEW,tail_quantiles
from src.utils.edge_uq_experiment_support import atomic_csv


def write_design_notes(root):
    formula=r"""# Actual implemented debiasing map

Inspected source: `meg_leadfield_qualification.local_uq`,
`edge_orthogonal_uq.fisher_row_moments`, `local_louis_information`,
`scope_dimension`, `all_edge_sandwich`, and `HybridVBARDVARXSSM._pack_A`.

For target i, beta_i concatenates A[lag,i,source], lag-major. The source-j
edge selector is c_j = arange(5)*20+j. The A scope has exactly 100 coordinates;
B and log Q are fixed, not profiled in this correction.

The saved score s_it is the likelihood-only observed-data Fisher score,
conditional on the canonical saved Kalman/RTS posterior at the frozen point.
It uses conditional first and second state moments, including lag covariance;
it is not a residual computed from smoothed means alone. The initial-density
A score is zero. Set g_i = sum_t s_it[:100]. There is no score centering,
penalty subtraction, or extra division/multiplication by T.

OLD raw likelihood information is complete conditional information minus
the ddof=1 Monte Carlo covariance of summed complete-data scores from the
original 50 saved FFBS-draw construction. These draws are NOT regenerated.
The exact saved information and scores are read from 36D's
PRIMARY/network_i/old_information.pkl. The 36C UQ and 36D construction use
the same fitted parameters, N_FFBS=50 and seed network_id+700.

H_i = sym(information[i,:100,:100]). The source checks numerical rank using
sigma > dimension*eps*sigma_max; indefinite but nonsingular H is allowed.
The production implementation solves H against I, via Cholesky if positive
definite or scipy's symmetric solve otherwise, then multiplies by g:

    delta_i = solve(H_i, I) @ g_i
    beta_db_i = beta_VB_i + delta_i

36EB solves the algebraically identical vector-RHS system H_i delta_i=g_i,
and reproduces saved centers under 36EA's rtol=1e-10, atol=1e-12 convention.
No inverse is formed for diagnostics or the HFD candidate.

For edge group G, W_G is the selected rows of H^-1. The source's profiled
information is (W_G[:,G])^-1 and effective score is s @ (H_eff @ W_G).T.
The block inverse identity yields H_eff^-1 sum effective_score = (H^-1 g)_G.
The remaining 95 A-row coordinates are the local nuisance coordinates.
The source additionally rejects rank-deficient nuisance blocks for each edge.

No ARD precision or covariance ridge is added to the center correction.
The ARD penalty influences the fitted point and therefore the likelihood
score, but is not explicitly inserted into H or g. The old covariance's
numerical_psd floor does NOT feed back into the center. HAC bandwidth 10
controls the original covariance meat, not the center formula.

Both H and g are SUM scaled, so the correction has coefficient units.
Replacing both with averages would algebraically cancel T, but 36EB does
not rescale either one.

The legitimate operator-only substitution is:

    H_HFD_i = sym(saved row_result.raw_information[1e-4])
    beta_HFD_db_i = beta_VB_i + solve(H_HFD_i, SAME g_i)

This is well-defined: saved HFD differentiates the SAME observed likelihood
A-row score at the SAME point, holding B and Q fixed. It changes only the
information operator. The saved HFD covariance is used unchanged for all
three centers; no new covariance or HAC calculation is performed.

SVD H=U diag(sigma) V.T gives delta=V[(U.T g)/sigma]. Each squared
amplitude contributes additively to the FULL ROW correction energy.
Restricting singular directions to individual edges destroys orthogonality;
edge component norms are therefore not called additive energy fractions.
The solver residual uses the predeclared historical reproduction tolerance.
Spectral reconstruction also records the dimension*eps*condition roundoff
bound, because nearly singular OLD systems amplify factorization roundoff.
"""
    (root/"debiasing_formula.md").write_text(formula,encoding="utf8")
    memo=r"""# Future 36EC: estimator-aligned geometry — design only

No 36EC differentiation, fit, JVP/VJP or covariance computation is executed
by 36EB. This note follows the actual frozen baseline estimator, rather
than assuming that an observed likelihood score is its estimating equation.

## Inspected implementation

`experiment_36a_scalable_edge_uq.fit_model` selects
HybridVBARDVARXSSMKnownCWithBQControls with free B, B ridge=0,
diagonal-Q shrinkage rho=.25, Q damping=.5, A-posterior uncertainty in Q,
a0=b0=.001 and posterior jitter 1e-8. Continuation preserves exactly the
order in `vb_ard_bq_continuation.continue_vb_ard_bq_fit`.

One actual iteration is:
1. Canonical smoothing at current A,B,Q with fixed C,R.
2. Compute conditional sufficient sums S_zz,S_zx,S_xx and input offsets.
3. Update q(A): precision S_zz/Qii + diag(alpha repeated over lags,
   fixed diagonal prior precision) + posterior_jitter I. Obtain mean and
   row posterior covariance by the source's Cholesky/solve or pinv fallback.
4. If companion spectral radius >=.98, rescale A toward radius .90 and
   repack its mean. This is an explicit piecewise stabilization branch.
5. Update q(alpha): shape=a0+p/2; rate=b0+(||A_group||²+tr(S_A,group))/2;
   mean=shape/rate, off diagonal only. The diagonal alpha entries are NaN
   placeholders, never differentiable state coordinates.
6. Update B using the OLD smoothed moments but NEW A:
   Gamma=(S_rr+lambda I)^-1 (S_rx-S_rz beta_new.T), then split by input lag.
   Frozen baseline lambda=0; it is not a tuning variable in 36EC.
7. Recompute Q sufficient offsets with NEW B and OLD smoothed moments.
   Use the residual second moment plus tr(S_A,new S_zz), divide by T-1,
   apply the existing positivity/floor branches and .25 shrinkage toward
   mean diagonal, then Q_new=.5 Q_old+.5 Q_candidate.
8. Smooth again at updated A,B,Q for objective and convergence bookkeeping.

## Fixed-point state and deterministic intermediates

A natural minimal state is eta=(packed A, B, diagonal Q, off-diagonal
alpha_mean). At these dimensions that is 2000+60+20+380=2460 scalars.
Use log coordinates for strictly positive Q/alpha only if their coordinate
transformation is included explicitly in the equation and selector maps.

The A-row posterior covariance is essential in alpha and Q updates.
It is deterministically recomputed during each sweep from eta and smoothed
sufficient statistics, so it can be eliminated from the minimal map or
retained in an augmented state with its defining equation. It cannot be
treated as frozen in derivatives. Alpha shape is fixed, and alpha rate/
log-mean are derived from the same update. Packed beta aliases A; histories,
random seeds, initialization, convergence counters, filtered/smoothed means,
state covariances, companion matrices and sufficient sums are deterministic
intermediates, not independent fixed-point coordinates. C,R,u and geometry
remain fixed. Initial-state and companion-jitter conventions must match.

Write one exact sweep as T(eta;y,u,C,R). Define F(eta)=eta-T(eta)=0 and
G=I-DT. This is NOT automatically equal to the likelihood Hessian. Q
damping, ARD posterior-moment updates and stability/floor/fallback branches
belong to this map. The 36EB HFD substitution addresses an information
operator only; it cannot establish alignment of this full map.

## Future analytic or matrix-free derivatives

Propagate directional sensitivities through the canonical Kalman and RTS
recursions, conditional sufficient statistics, Cholesky/linear solves, ARD
moment update, B solve, and Q shrinkage/damping. For H x=b use
dx=solve(H, db-dH x), never an explicit inverse. Reverse adjoints give
VJPs; forward tangents give JVPs. Then Gv=v-DT[v] and G.T v=v-DT.T[v].
AD may validate these recursions on small saved cases but should not define
an unexamined differentiation through numerical pinv thresholds or branches.
Audit the active spectral-radius rescaling, Q floors, posterior fallback and
convergence branch from saved fits before declaring differentiability.
Repeated/complex dominant eigenvalues and branch boundaries require an
explicit non-smooth treatment; do not silently stop their derivatives.

For edge selector R_g solve G.T Z=R_g.T using matrix-free nonsymmetric
iterative solves with explicit residual and conditioning diagnostics. Do not
form G^-1 or assume symmetry/SPD. Block preconditioning may use analytic
update blocks, but must not replace the scientific estimating equation.
Validate JVP/VJP adjoint identities and small-system reference solves without
central finite differences before considering scale-up.

## Estimating-function covariance remains a scientific design task

Define per-time psi_t for the ACTUAL fixed-point estimating equation,
including how global ARD/regularization, the Q update and posterior covariance
terms enter. A sweep residual is not automatically a sum of independent
likelihood scores. Specify its stochastic perturbation/influence definition
and initial-boundary terms before projecting q_t=Z.T psi_t and applying a
low-dimensional HAC covariance. Do not reuse the old likelihood score as
psi_t merely because it is already saved. Keep development/confirmation
separate and preserve all frozen point estimates for diagnostic comparisons.

## Evidence to carry forward

Read this experiment's reproduction_check.json, row_operator_diagnostics.csv,
row_spectral_decomposition_summary.csv, target_360102_row13_forensics.csv,
development_decision.json and execution_report.md. These identify whether
OLD curvature amplification is sufficient to explain the observed center
failure and whether substantial calibration/score-equation problems remain
after replacing only that operator. They do not themselves implement or
validate estimator-aligned inference. 36EC must remain a separate experiment.
"""
    (root/"future_36ec_estimator_aligned_design.md").write_text(memo,encoding="utf8")


def plots(root,row_frame,edge_frame,directions,metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out=root/"plots";out.mkdir(exist_ok=True)
    def scatter(frame,x,y,name,title,group=None):
        fig,ax=plt.subplots(figsize=(6,5))
        groups=frame.groupby(group) if group else [("all",frame)]
        for label,part in groups:
            finite=np.isfinite(part[x])&np.isfinite(part[y])&(part[x]>0)&(part[y]>0)
            ax.scatter(part.loc[finite,x],part.loc[finite,y],s=13,alpha=.5,label=label)
        ax.set(xlabel=x,ylabel=y,title=title,xscale="log",yscale="log")
        if group:ax.legend()
        fig.tight_layout();fig.savefig(out/name,dpi=150);plt.close(fig)
    scatter(edge_frame,"OLD_correction_norm","HFD_correction_norm","01_correction_norms.png","Operator-only correction sizes")
    scatter(row_frame,"condition_number","correction_norm","02_condition_vs_correction.png","Row conditioning and correction",'operator')
    scatter(row_frame,"sigma_min","correction_norm","03_sigma_min_vs_correction.png","Fragile information directions",'operator')
    scatter(row_frame,"driving_norm","correction_norm","04_driver_vs_correction.png","Same score; different operator",'operator')
    fig,ax=plt.subplots(figsize=(6.4,4.7))
    for label,part in row_frame.groupby('operator'):
        ax.plot([1,2,5,10],[part[f'correction_energy_smallest_{k}_fraction'].median() for k in (1,2,5,10)],'o-',label=label)
    ax.set(xlabel='Number of smallest singular directions',ylabel='Median fraction of full-row correction energy');ax.legend()
    fig.tight_layout();fig.savefig(out/'05_fragile_energy.png',dpi=150);plt.close(fig)
    scatter(edge_frame,"E_OLD","E_HFD","06_truth_distance.png","Corrected-center truth distances",'true_link')
    scatter(edge_frame.loc[~edge_frame.true_link],"OLD_Wald","HFD_Wald","07_null_Wald.png","Null-edge Wald statistic")
    fig,ax=plt.subplots(figsize=(7,4.8))
    forensic=directions.loc[(directions.true_network_id==360102)&(directions.target==13)]
    for label,part in forensic.groupby('operator'):
        ax.semilogy(part.spectral_direction,part.correction_energy_fraction,'o-',markersize=3,label=label)
    ax.set(xlabel='Singular direction: largest sigma first, smallest last',ylabel='Fraction of correction energy',title='360102 target 13');ax.legend()
    fig.tight_layout();fig.savefig(out/'08_row13_spectral_energy.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4.8))
    for variant,part in metrics.loc[metrics.split=='development'].groupby('covariance_estimator'):
        ax.scatter(part.zero_FPR.mean(),part.TPR.mean(),label=variant,s=70)
    ax.set(xlabel='Null FPR',ylabel='TPR',title='Development: identical saved HFD covariance');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'09_FPR_TPR.png',dpi=150);plt.close(fig)


def finish(root,config,results,decision,confirmation,bootstrap):
    rows=pd.DataFrame([v for r in results for v in r['rows']])
    directions=pd.DataFrame([v for r in results for v in r['directions']])
    edges=pd.DataFrame([v for r in results for v in r['edges']])
    metrics=pd.DataFrame([v for r in results for v in r['metrics']])
    comparisons=pd.DataFrame([v for r in results for v in r['comparison']])
    edges=edges.merge(rows.loc[rows.operator=='OLD',['true_network_id','target','condition_number','sigma_min','driving_norm','amplification_ratio','correction_energy_smallest_1_fraction']],on=['true_network_id','target'],validate='many_to_one')
    for frame,keys in ((metrics,['true_network_id','covariance_estimator']),(edges,['true_network_id','target','source']),
                       (rows,['true_network_id','target','operator'])):
        if frame.duplicated(keys).any():raise AssertionError('Duplicate scientific output rows')
    for name,value in (('row_operator_diagnostics',rows),('row_spectral_decomposition_summary',[v for r in results for v in r['spectral_summary']]),
        ('row_spectral_directions',directions),('edge_correction_diagnostics',edges),('old_vs_hfd_operator_comparison',comparisons),
        ('hfd_consistent_center',[v for r in results for v in r['coefficients']]),('network_method_metrics',metrics)):
        atomic_csv(value,root/(name+'.csv'))
    dev=[v for r in results for v in r['metrics'] if v['split']=='development']
    summary=summarize_metrics(dev,'development');atomic_csv(summary,root/'development_summary.csv')
    quantiles=tail_quantiles([e for r in results for e in r['edges'] if e['split']=='development'])
    atomic_csv(quantiles,root/'correction_quantiles.csv')
    forensic=[v for r in results for v in r['forensic']]
    forensic += [{**r,'record_type':'target_row'} for r in rows.loc[(rows.true_network_id==360102)&(rows.target==13)].to_dict('records')]
    forensic += [{**r,'record_type':'spectral_direction'} for r in directions.loc[(directions.true_network_id==360102)&(directions.target==13)].to_dict('records')]
    for operator,part in rows.loc[rows.split=='development'].groupby('operator'):
        for label,q in (('median_correction_row',.5),('q90_correction_row',.9)):
            target=part.correction_norm.quantile(q);reference=part.loc[(part.correction_norm-target).abs().idxmin()].to_dict()
            forensic.append({**reference,'record_type':'reference_row','reference_label':label})
        for k,reference in enumerate(part.nsmallest(3,'correction_norm').to_dict('records'),1):
            forensic.append({**reference,'record_type':'reference_row','reference_label':f'smallest_correction_control_{k}'})
    atomic_csv(forensic,root/'target_360102_row13_forensics.csv')
    top=[]
    for operator in ('OLD','HFD'):
        for measure in ('correction_norm','correction_D2'):
            for rank,edge in enumerate(edges.loc[edges.split=='development'].nlargest(20,operator+'_'+measure).to_dict('records'),1):
                diagnostic=rows.loc[(rows.true_network_id==edge['true_network_id'])&(rows.target==edge['target'])&(rows.operator==operator)].iloc[0]
                top.append({**edge,'operator':operator,'ranking_metric':measure,'rank':rank,
                    'operator_sigma_min':diagnostic.sigma_min,'operator_condition_number':diagnostic.condition_number,
                    'driving_vector_norm':diagnostic.driving_norm,'row_amplification_ratio':diagnostic.amplification_ratio})
    atomic_csv(top,root/'catastrophic_correction_audit.csv')
    truth=[]
    for (split,n,active),part in edges.groupby(['split','true_network_id','true_link']):
        truth.append({'split':split,'true_network_id':n,'true_link':active,'n_edges':len(part),
            **{f'{stat}_{key}':float(getattr(part[key],stat)()) for key in ('E_VB','E_OLD','E_HFD') for stat in ('mean','median')},
            'fraction_HFD_closer_than_VB':float(part.HFD_closer_than_VB.mean()),'fraction_HFD_closer_than_OLD':float(part.HFD_closer_than_OLD.mean()),
            'mean_HFD_minus_VB_truth_distance':float((part.E_HFD-part.E_VB).mean()),'median_HFD_minus_VB_truth_distance':float((part.E_HFD-part.E_VB).median()),
            'mean_HFD_minus_OLD_truth_distance':float((part.E_HFD-part.E_OLD).mean()),'median_HFD_minus_OLD_truth_distance':float((part.E_HFD-part.E_OLD).median())})
    atomic_csv(truth,root/'truth_distance_summary.csv')
    association=[]
    for (n,transition),part in edges.loc[~edges.true_link].groupby(['true_network_id','36EA_transition_VB_to_OLDDB']):
        association.append({'true_network_id':n,'transition':transition,'n_edges':len(part),
            **{f'{stat}_{key}':float(getattr(part[key],stat)()) for key in ('condition_number','sigma_min','driving_norm','amplification_ratio','correction_energy_smallest_1_fraction') for stat in ('mean','median')},
            'interpretation':'descriptive edge distribution; repeated row diagnostics, no independent-edge inference'})
    atomic_csv(association,root/'transition_operator_association.csv')
    if confirmation['status']=='NOT_RUN_DEVELOPMENT_GATE_FAILED':
        atomic_csv([confirmation],root/'confirmation_summary.csv');atomic_csv([{'status':confirmation['status'],'n_resamples':0}],root/'paired_network_bootstrap.csv')
    else:
        cs=summarize_metrics(metrics.to_dict('records'),'confirmation')
        atomic_csv([{**v,**confirmation} for v in cs],root/'confirmation_summary.csv');atomic_csv(bootstrap,root/'paired_network_bootstrap.csv')
    flat={k:json.dumps(v,sort_keys=True) if isinstance(v,dict) else v for k,v in decision.items()}
    flat.update(OLD_DB_reproduced=True,EA_reproduced=True,HFD_substitution_status='WELL_DEFINED_SAME_A_SCOPE',confirmation_status=confirmation['status'],
        new_fits=0,new_HFD_directions=0,new_FFBS_trajectories=0,new_Kalman_RTS_evaluations=0,production_method_promoted=False)
    atomic_csv([flat],root/'decision_summary.csv')
    plots(root,rows,edges,directions,metrics)
    line=['# Experiment 36EB — Debiasing Operator Geometry','',
        f"Mechanism: **{decision['mechanism']}**",f"Candidate: **{decision['candidate_status']}**",f"Full historical eligibility: {decision['full_eligibility']}",
        f"Confirmation: {confirmation['status']}",'',
        'The actual map was reproduced before candidate evaluation. See debiasing_formula.md: beta_db = beta_VB + solve(sym(H_OLD), sum saved Fisher scores), scope A, positive sign, SUM scaling, no extra T or prior term. The operator-only HFD substitution is mathematically well-defined. No large fitted model was deserialized.','',
        '## Development comparison (equal network weights)','',
        '| Metric | VB center | OLD DB | HFD-consistent DB |','|---|---:|---:|---:|']
    by={v['covariance_estimator']:v for v in summary}
    for key in ('zero_FPR','TPR','active_marginal_coverage','active_zSD','active_group_coverage','active_D2','active_RMSE','null_RMSE','active_mean_group_norm','null_mean_group_norm'):
        line.append('| '+key+' | '+' | '.join(f'{by[v][key]:.8g}' for v in (VB,OLD,NEW))+' |')
    line += ['',f"FPR reduction versus OLD: {decision['FPR_reduction_vs_OLD']:.8g}; TPR change: {decision['TPR_change_vs_OLD']:.8g}.",
        'All three centers use the exact same saved HFD covariance. SE and algebraic widths 2*1.96*SE are identical. Inference uses the unchanged production eligibility, solves, chi-square tests and denominators.','',
        '## Why corrections become large','',
        'The SVD expansion delta = sum_r (u_r.T g / sigma_r) v_r separates score magnitude, alignment and operator amplification. Small sigma alone is insufficient: projections and correction-energy fractions are reported for every row. No singular value or correction is clipped, truncated or damped.','']
    forensic_rows=rows.loc[(rows.true_network_id==360102)&(rows.target==13)]
    for row in forensic_rows.to_dict('records'):
        line.append(f"- Target 360102/13 {row['operator']}: ||g||={row['driving_norm']:.8g}, ||delta||={row['correction_norm']:.8g}, sigma_min={row['sigma_min']:.8g}, condition={row['condition_number']:.8g}, amplification={row['amplification_ratio']:.8g}; smallest-1 energy={row['correction_energy_smallest_1_fraction']:.8g}, smallest-5={row['correction_energy_smallest_5_fraction']:.8g}.")
    old_rows=rows.loc[(rows.split=='development')&(rows.operator=='OLD')]
    line += ['',f"OLD development row reference: median ||g||={old_rows.driving_norm.median():.8g}, q90 ||g||={old_rows.driving_norm.quantile(.9):.8g}; median ||delta||={old_rows.correction_norm.median():.8g}, q90 ||delta||={old_rows.correction_norm.quantile(.9):.8g}.",
        'The forensic CSV includes all singular projections, per-source corrections, median/q90 reference rows and three smallest-correction control rows for each operator. Full-row spectral energies are additive; edge-restricted component norms are not additive energies.','',
        '## Tail audit (off-diagonal edges only; no catastrophic-edge cutoff)','',
        '| Operator | Measure | Median | q90 | q95 | q99 | Maximum |','|---|---|---:|---:|---:|---:|---:|']
    for q in quantiles:line.append('| '+q['variant']+' | '+q['metric']+' | '+' | '.join(f'{q[k]:.8g}' for k in ('median','q90','q95','q99','maximum'))+' |')
    line += ['',f"Frozen q99/max reductions >=25%, both Euclidean norm and D²: {json.dumps(decision['tail_reduction_checks'],sort_keys=True)}.",
        'The largest 20 corrections under each size measure and each operator are listed with source-edge identity, truth status, norms, distances and row operator/driver diagnostics.','',
        '## Truth accuracy versus significance','']
    for active,label in ((True,'True edges'),(False,'Null edges')):
        part=edges.loc[(edges.split=='development')&(edges.true_link==active)]
        line.append(f"{label}: mean E(VB)/E(OLD)/E(HFD) = {part.E_VB.mean():.8g} / {part.E_OLD.mean():.8g} / {part.E_HFD.mean():.8g}; HFD closer than VB on {part.HFD_closer_than_VB.mean():.4%}, and closer than OLD on {part.HFD_closer_than_OLD.mean():.4%} of edges.")
    line += ['',
        'Higher TPR is not by itself proof of better point estimation. Truth-distance, coefficient RMSE and correction quantiles are reported separately so significance inflation is not confused with improved estimation.','',
        f"Material active-calibration improvements: {json.dumps(decision['material_active_calibration_improvements'],sort_keys=True)}. Promising status requires at least 3/4, FPR improvement >=0.10, TPR loss <=0.10, the approved four-part tail rule, and numerical validity. No extra near-VB FPR cutoff was invented; the TPR guardrail addresses loss of signal. Full eligibility is separate and uses the historical ranges.",'',
        '## Operator versus score/estimating-equation evidence','',
        f"Operator evidence: {decision['operator_evidence']}. Residual correction-driving equation evidence: {decision['residual_score_equation_evidence']}.",
        'Residual score-equation evidence is conservatively labeled only when the HFD correction still inflates BOTH active and null mean truth distances by at least 25% versus VB, fails full eligibility and is not promising. This does not prove that the canonical likelihood score was computed incorrectly. Otherwise scientific non-identifiability is retained as MECHANISM_AMBIGUOUS; no new condition-number or driving-norm cutoff is used.','',
        f"Confirmation: {confirmation['status']}. "+('Confirmation candidate arrays were not opened.' if confirmation['status']=='NOT_RUN_DEVELOPMENT_GATE_FAILED' else 'The frozen candidate was evaluated on 360106/360108. Only two independent networks are available; the historical 5000 paired-network bootstrap is descriptive sensitivity analysis, not strong frequentist evidence.'),'',
        '## Scope and reproducibility','',
        'Runtime: RUNTIME_PLACEHOLDER. All fitting, updates, Kalman/RTS, FFBS/Louis, HFD and finite-difference calls are guarded. Protected historical hashes are verified after execution. No 36EC derivatives, fixed-point solves or covariance calculations were executed. The design-only memo follows the actual update sequence, including posterior A covariance, ARD, B/Q updates and numerical branches.','',
        'The UQ problem is not declared solved. A promising operator correction requires further validation; it is not promoted to production.','',decision['recommendation']]
    (root/'execution_report.md').write_text('\n'.join(line)+'\n',encoding='utf8')
