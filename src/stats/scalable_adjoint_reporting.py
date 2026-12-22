"""36EC-C descriptive engineering comparisons; no statistical inference."""
import json
from pathlib import Path
import numpy as np
from src.utils.edge_uq_experiment_support import atomic_json,atomic_csv,checkpoint_load,configuration_digest


def reference_edges(config):
    from src.stats.scalable_adjoint_workflow import SOURCE,panel
    rows=[]
    for edge in panel(config):
        n,i,j=(edge[k] for k in ('network','target','source'))
        result=checkpoint_load(SOURCE/f'checkpoints/edge_{n}_{i}_{j}_poly_base.pkl',config['parent_digest'])
        s=result['summary']
        rows.append(dict(network=n,target=i,source=j,roles=edge['roles'],strategy='POLY',RHS_count=5,
            accuracy_pass=s['passed'],maximum_true_residual=s['maximum_true_residual'],maximum_dual_error=s['maximum_dual_error'],
            iterations=s['GMRES_iterations'],operator_calls=s['operator_calls'],preconditioner_calls=s['preconditioner_calls'],
            solve_seconds=s['wall_seconds']-s['linearization_build_seconds'],setup_seconds=s['linearization_build_seconds'],
            solve_primal_equivalents=s['primal_sweep_equivalents'],historical_primal_equivalents=s['primal_sweep_equivalents'],
            peak_RAM_bytes=s['peak_RAM_bytes'],historical=True))
    return rows


def write_documents(config):
    from src.stats.scalable_adjoint_workflow import OUTPUT
    root=OUTPUT
    atomic_csv([dict(source_file=p,sha256=h,historical_file_written=False) for p,h in config['protected_inputs'].items()],root/'source_manifest.csv')
    (root/'experiment_lineage.md').write_text(
        '# Experiment 36EC-C lineage\n\n36EC-A validated Gv and 36EC-B validated G^T w. '
        '36EC-B completed as ADJOINT_SOLVE_COMPUTATIONALLY_UNACCEPTABLE. '
        '36EC-C now studies scalable numerical solvers on the identical frozen physical estimator.\n\n'
        'The unexecuted estimating-function study called 36EC-C in the historical 36EC-B memo '
        'is renamed 36EC-D in all new documentation. The historical memo is unchanged.\n',encoding='utf8')
    (root/'solver_equations.md').write_text(
        '# Frozen numerical equations\n\n'
        'The scientific target is G^T z=r, G=I-DT, eta=(A,B,Q,alpha), dimension 2460. '
        'Only development networks 360100,360101,360102 are loaded. No fitting or inference occurs.\n\n'
        'D contains the four frozen-state block RMS values, floored at 1e-12. '
        'Atilde=D G^T D^-1, btilde=D r, xtilde=D z. '
        'All qualification uses ||G^T z-r||/max(1,||r||)<=1e-8 and the original dual tolerance 1e-8.\n\n'
        'The polynomial inverse is M0=sum_{j=0}^3 Jtail^j. '
        'Its scaled forward action is D^-1 M0 D and adjoint action D M0^T D^-1. '
        'The authoritative frozen-moment update primitives supply the forward polynomial partner; '
        'explicit transpose tests validate it. The full production JVP/VJP code is unchanged.\n\n'
        'S columns are eta[k+1]-eta[k]; Y columns are S[k]-S[k+1]. '
        'Scaled secants are D^-1 S,D^-1 Y. '
        'M=M0+(S-M0Y)Y+, using thin SVD, sigma/sigma_max>=1e-8, never normal equations. '
        'M^T w=M0^T w+(Y+)^T(S-M0Y)^T w.\n\n'
        'SciPy GMRES uses left inverse preconditioning P Atilde x=P btilde, matching the '
        '36EC-B solver convention. SciPy GCROT uses flexible right inverse preconditioning '
        '(its M argument); x is the scaled physical solution, not the auxiliary Krylov variable. '
        'Both use at most 40 new inner vectors per cycle and 400 inner iterations per RHS. '
        'For GCROT, m is reduced by max(k-len(CU),0) to offset the library expansion. '
        'One GCROT outer cycle per call exposes a safe checkpoint boundary. Only actual (C,U) '
        'pairs persist; the library-appended (None,x) solution pseudovector is discarded. '
        'No custom eigensolver is introduced. These structural solver differences are reported.\n\n'
        'Recycle state is hashed to network, frozen input artifact, D, preconditioner and k. '
        'It persists across lag order 1..5 and the exact historical edge order within each network. '
        'One network worker retains its linearization throughout all stages. '
        'Restart checkpoints contain x, CU and cumulative work counters together. '
        'A resumed worker may rebuild the cache; every rebuild is recorded.\n\n'
        'Stability rejection is frozen at probe amplification>1e8 or normalized roundoff sensitivity>1e-6, '
        'or nonfinite/nondeterministic output. No clipping. Candidate dimensions m={10,20,40}, k={10,20}.\n\n'
        'Screen after the first three complete edges: if numerically correct, median edge cost>250 '
        'and median operator-call reduction<20%, stop that strategy before full-panel evaluation. '
        'A distinct recycling strategy can still use a numerically qualified multisecant factor. '
        'Candidate selection uses common observed edges when early stopping truncates a panel.\n\n'
        'Setup includes new provenance/scale/secant/JVP validation, low-rank construction, cache builds '
        'and preconditioner probes. Diagnostic setup is charged to each strategy as a deployment '
        'requirement; it is never amortized across unrelated competing strategies. '
        'Historical fitting is not charged. Bootstrap is the first RHS per network, and marginal '
        'work is all later RHS. Observed setup is allocated equally across that network audit edges.\n\n'
        'Multisecant factors and recycle vectors are numerical tools, not covariances, posterior '
        'Hessians, estimating equations, or neuroscience quantities.\n',encoding='utf8')
    (root/'future_36ec_d_estimating_function_design.md').write_text(
        '# Future 36EC-D (not executed)\n\n'
        'Proceed only if all 36EC-C gates pass. Derive F(eta,P)=0 from the actual VB/ARD estimator '
        'and G d eta + F_P dP=0. For G^T Zg=Rg^T, projected stochastic perturbations must '
        'come from this estimator; do not automatically substitute observed-likelihood scores. '
        '36EC-C establishes no covariance calibration, confidence regions, p-values, FPR/TPR, '
        'or improved coefficient estimates.\n',encoding='utf8')


def write_preparation(config,prepared,tiny):
    from src.stats.scalable_adjoint_workflow import OUTPUT
    root=OUTPUT
    groups={'equilibration_scales.csv':'scales','equilibration_validation.csv':'equilibration_validation',
        'block_scaling_diagnostics.csv':'block_responses','history_secant_manifest.csv':'secant_manifest',
        'secant_quality_validation.csv':'secant_quality','secant_singular_values.csv':'secant_spectra',
        'secant_column_correlations.csv':'secant_correlations'}
    for filename,key in groups.items():
        rows=[dict(network=p['network'],**{k:v for k,v in r.items() if k!='network'}) for p in prepared for r in p[key]]
        if key=='equilibration_validation': rows.append(dict(network='tiny',check='independent_back_transform',**tiny))
        atomic_csv(rows,root/filename)
    atomic_csv([p['history_audit'] for p in prepared],root/'history_provenance_audit.csv')
    regression=[r for p in prepared for r in p['operator_regression']]
    atomic_json(dict(passed=all(r['passed'] for r in regression),tolerance=1e-9,rows=regression),root/'36ecb_operator_regression.json')
    dynamic=[]
    for p in prepared:
        rows=p['block_responses']
        if not rows: continue
        for coordinate,key in [('physical','physical_response_norm'),('scaled','transformed_response_norm')]:
            norms=[r[key] for r in rows if r[key]>0]
            dynamic.append(dict(network=p['network'],coordinates=coordinate,block_dynamic_range=max(norms)/min(norms)))
    atomic_csv(dynamic,root/'block_response_dynamic_range.csv')
    atomic_json(dict(status='PREPARATION_VALIDATED_SOLVES_PENDING',full_experiment_completed=False),root/'preparation_status.json')


def strategy_family(key):
    return key.split('_m')[0].split('_k')[0]


def reduction(a,b):
    return float(1-b/a) if a else float('nan')


def compare_component(before,after):
    common=set((r['network'],r['target'],r['source']) for r in before)&set((r['network'],r['target'],r['source']) for r in after)
    a=[r for r in before if (r['network'],r['target'],r['source']) in common]
    b=[r for r in after if (r['network'],r['target'],r['source']) in common]
    if not common: return dict(common_edges=0,materially_supported=False)
    calls=reduction(np.median([r['operator_calls'] for r in a]),np.median([r['operator_calls'] for r in b]))
    cost=reduction(np.median([r['amortized_edge_cost'] for r in a]),np.median([r['amortized_edge_cost'] for r in b]))
    ram=max(r['peak_RAM_bytes'] for r in b)/max(r['peak_RAM_bytes'] for r in a)
    accuracy=all(r['accuracy_pass'] for r in a+b)
    return dict(common_edges=len(common),operator_call_reduction=calls,primal_cost_reduction=cost,
        RAM_ratio=ram,accuracy_pass=accuracy,materially_supported=bool(calls>=.2 and ram<=1.25 and accuracy))


def write_results(config,screens,selections,forced_status=None):
    from src.stats.scalable_adjoint_workflow import OUTPUT,SOURCE,NETWORKS,panel,strategy_key
    root=OUTPUT; digest=configuration_digest(config); cp=root/'checkpoints'
    prepared=[checkpoint_load(cp/f'prepared_{n}.pkl',digest) for n in NETWORKS]
    refs=reference_edges(config); all_edges=refs+[checkpoint_load(p,digest) for p in sorted(cp.glob('edge_*.pkl'))]
    rhs=[];history=[];probes=[];setups=[];memory=[];preconditioners=[];amortization=[]
    for edge in refs:
        n,i,j=(edge[k] for k in ('network','target','source'))
        archived=checkpoint_load(SOURCE/f'checkpoints/edge_{n}_{i}_{j}_poly_base.pkl',config['parent_digest'])
        if archived is None:
            continue  # Tiny mocked reporting fixtures have no archived RHS arrays.
        for lag,s in enumerate(archived['RHS']):
            rhs.append(dict(network=n,target=i,source=j,lag=lag+1,strategy='POLY',
                iterations=s['iterations'],cycles=s['restarts'],operator_calls=s['operator_calls'],
                preconditioner_calls=s['preconditioner_calls'],wall_seconds=s['wall_seconds'],
                true_residual=s['true_residual'],maximum_dual_error=edge['maximum_dual_error'],
                status=s['status'],peak_RAM_bytes=s.get('peak_RAM_bytes',edge['peak_RAM_bytes']),
                recycle_vectors=0,historical=True))
    for path in sorted(cp.glob('rhs_*.pkl')):
        # Strategy contains underscores; parse the four trailing numeric fields.
        prefix,n,i,j,lag=path.stem.rsplit('_',4); key=prefix.removeprefix('rhs_')
        s=checkpoint_load(path,digest)
        row=dict(network=int(n),target=int(i),source=int(j),lag=int(lag)+1,strategy=key,
            iterations=s['iterations'],cycles=s['cycles'],operator_calls=s['operator_calls'],preconditioner_calls=s['preconditioner_calls'],
            wall_seconds=s['wall_seconds']+s.get('dual_seconds',0.),true_residual=s['true_residual'],
            maximum_dual_error=s.get('maximum_dual_error',float('nan')),status=s['status'],
            peak_RAM_bytes=s.get('peak_RAM_bytes',0),recycle_vectors=len(s['CU']))
        rhs.append(row)
        history.extend(dict(network=int(n),target=int(i),source=int(j),lag=int(lag)+1,strategy=key,**h) for h in s['history'])
    for p in sorted(cp.glob('probes_*.pkl')): probes.extend(checkpoint_load(p,digest))
    atomic_csv(probes,root/'preconditioner_probe_quality.csv')
    for p in sorted(cp.glob('preconditioner_*.pkl')):
        _,n,m=p.stem.split('_'); v=checkpoint_load(p,digest)
        preconditioners.append(dict(network=int(n),m=int(m),rank=v['rank'],setup_seconds=v['setup_seconds'],
            SVD_QR_seconds=v['factorization_seconds'],base_application_seconds=v['base_application_seconds'],
            largest_singular_value=float(v['singular_values'][0]),smallest_retained_singular_value=float(v['singular_values'][v['rank']-1]) if v['rank'] else 0.,
            low_rank_correction_norm=v['correction_norm'],storage_bytes=v['storage_bytes']))
    atomic_csv(preconditioners,root/'multisecant_preconditioner_diagnostics.csv')
    for key in sorted(set(e['strategy'] for e in all_edges)):
        for n in NETWORKS:
            edges=[e for e in all_edges if e['strategy']==key and e['network']==n]
            if not edges: continue
            primal=checkpoint_load(SOURCE/f'checkpoints/bench_{n}_primal.pkl',config['parent_digest'])['measurement']['wall_seconds']
            prep=next(p for p in prepared if p['network']==n)
            builds=checkpoint_load(cp/f'cache_builds_{n}.pkl',digest) or []
            if key=='POLY':
                setup=float(np.median([e['setup_seconds'] for e in edges]))
                diagnostic=0.;rebuilds=1
            else:
                diagnostic=prep['diagnostic_seconds']
                setup=diagnostic+sum(b['seconds'] for b in builds)+max(e['setup_seconds'] for e in edges)
                setup+=sum(r.get('diagnostic_seconds',0.) for r in probes if r['network']==n and r['strategy']==key)
                rebuilds=len(builds)
            subset=[r for r in rhs if r['network']==n and r['strategy']==key]
            ordered=[]
            for edge in [e for e in panel(config) if e['network']==n]:
                ordered.extend(r for r in sorted(subset,key=lambda r:r['lag']) if r['target']==edge['target'] and r['source']==edge['source'])
            bootstrap=ordered[0]['wall_seconds'] if ordered else (edges[0]['solve_seconds']/5)
            marginal=float(np.mean([r['wall_seconds'] for r in ordered[1:]])) if len(ordered)>1 else float(np.mean([e['solve_seconds']/5 for e in edges]))
            setup_cost=setup/primal;bootstrap_cost=bootstrap/primal;marginal_cost=marginal/primal
            setups.append(dict(network=n,strategy=key,setup_seconds=setup,setup_primal_equivalents=setup_cost,
                diagnostic_setup_seconds=diagnostic,cache_builds=rebuilds,bootstrap_RHS_cost=bootstrap_cost,
                marginal_RHS_cost=marginal_cost,observed_edges=len(edges),
                observed_amortized_edge_cost=(setup+sum(e['solve_seconds'] for e in edges))/primal/len(edges),
                projected_380_edge_cost=setup_cost+bootstrap_cost+1900*marginal_cost,
                projection='measured marginal RHS mean; no guarantee marginal rate remains stable for all 380 edges'))
            for e in edges:
                e['network_amortized_edge_cost']=(e['solve_seconds']+setup/len(edges))/primal
                e['amortized_edge_cost']=e['historical_primal_equivalents'] if key=='POLY' else e['network_amortized_edge_cost']
            cache=prep['linearization_cache_bytes']
            rank_bytes=max((v['storage_bytes'] for v in preconditioners if v['network']==n and f"_m{v['m']}" in key),default=0)
            k=int(key.rsplit('_k',1)[1]) if '_k' in key else 0
            memory.append(dict(network=n,strategy=key,linearization_cache_bytes=cache,scaling_bytes=2460*8,
                polynomial_persistent_extra_bytes=0,multisecant_bytes=rank_bytes,
                S_bytes=2460*(int(key.split('_m')[1].split('_')[0]) if '_m' in key else 0)*8,
                Y_bytes=2460*(int(key.split('_m')[1].split('_')[0]) if '_m' in key else 0)*8,
                recycle_bytes=2*2460*k*8,krylov_vector_estimate_bytes=(2*40+1)*2460*8,
                full_edge_process_lifetime_peak_bytes=max(e['peak_RAM_bytes'] for e in edges),
                measurement='fresh network worker OS lifetime peak across candidate factors; shared trajectory cache'))
    atomic_csv(all_edges,root/'edge_solver_results.csv');atomic_csv(rhs,root/'rhs_solver_results.csv')
    atomic_csv(history,root/'solver_iteration_history.csv');atomic_csv(history,root/'recycling_iteration_trajectories.csv')
    atomic_csv(memory,root/'memory_scaling_summary.csv');atomic_csv(setups,root/'setup_amortization_summary.csv')
    atomic_csv(setups,root/'network_cost_projection.csv')
    m=(selections.get('multisecant') or {}).get('selected')
    selected_keys=dict(POLY='POLY',EQ_POLY='EQ_POLY')
    if m: selected_keys['EQ_MSEC']=strategy_key('EQ_MSEC',m)
    for kind in ('EQ_POLY_RECYCLE','EQ_MSEC_RECYCLE'):
        sel=selections.get(kind)
        if sel: selected_keys[kind]=sel['strategy']
    comparisons=[]; selected_rows={}
    expected=len(panel(config))
    for family in ('POLY','EQ_POLY','EQ_MSEC','EQ_POLY_RECYCLE','EQ_MSEC_RECYCLE'):
        key=selected_keys.get(family); edges=[e for e in all_edges if e['strategy']==key]
        selected_rows[family]=edges
        if not edges:
            comparisons.append(dict(strategy=family,candidate=key,status='NOT_QUALIFIED_OR_SCREENED_OUT',completed_edges=0,full_panel=False,accuracy_pass=False));continue
        costs=[e['amortized_edge_cost'] for e in edges];calls=[e['operator_calls'] for e in edges]
        network=[s for s in setups if s['strategy']==key]
        screening=next((s['status'] for s in screens if s['strategy']==key and s['status']!='completed'),None)
        full=len(edges)==expected
        accurate=all(e['accuracy_pass'] for e in edges)
        comparisons.append(dict(strategy=family,candidate=key,status=screening or ('completed' if full else 'partial'),
            scaling=family!='POLY',multisecant='MSEC' in family,recycling='RECYCLE' in family,
            setup_cost=float(np.mean([s['setup_primal_equivalents'] for s in network])),
            median_edge_cost=float(np.median(costs)),q90_edge_cost=float(np.quantile(costs,.9)),maximum_edge_cost=max(costs),
            median_VJP_calls=float(np.median(calls)),q90_VJP_calls=float(np.quantile(calls,.9)),maximum_VJP_calls=max(calls),
            projected_network_cost=float(np.mean([s['projected_380_edge_cost'] for s in network])),
            median_marginal_edge_cost=5*float(np.median([s['marginal_RHS_cost'] for s in network])),
            peak_RAM_bytes=max(e['peak_RAM_bytes'] for e in edges),accuracy_pass=accurate,full_panel=full,completed_edges=len(edges),
            feasible=bool(full and accurate and np.median(costs)<=50 and np.quantile(costs,.9)<=100)))
    atomic_csv(comparisons,root/'full_strategy_comparison.csv')
    screen_rows=[]
    for s in screens:
        edges=s['edges']
        screen_rows.append(dict(strategy=s['strategy'],status=s['status'],completed_edges=len(edges),
            accuracy_pass=bool(edges) and all(e['accuracy_pass'] for e in edges),
            median_calls=float(np.median([e['operator_calls'] for e in edges])) if edges else None,
            median_cost=float(np.median([e['solve_primal_equivalents'] for e in edges])) if edges else None,
            m=s.get('m'),k=s.get('k')))
    atomic_csv(screen_rows,root/'strategy_screening_summary.csv')
    atomic_csv([r for r in screen_rows if '_m' in r['strategy'] and '_k' not in r['strategy']],root/'multisecant_candidate_summary.csv')
    atomic_csv([r for r in screen_rows if '_k' in r['strategy']],root/'recycling_candidate_summary.csv')
    ablations=[]
    for name,a,b in [('EQUILIBRATION','POLY','EQ_POLY'),('MULTISECANT','EQ_POLY','EQ_MSEC'),
                     ('RECYCLE_GIVEN_POLY','EQ_POLY','EQ_POLY_RECYCLE'),('RECYCLE_GIVEN_MSEC','EQ_MSEC','EQ_MSEC_RECYCLE')]:
        ablations.append(dict(component=name,before=a,after=b,**compare_component(selected_rows[a],selected_rows[b])))
    atomic_csv(ablations,root/'component_ablation_summary.csv')
    atomic_csv([dict(strategy=e['strategy'],network=e['network'],target=e['target'],source=e['source'],operator_calls=e['operator_calls'],
        preconditioner_calls=e['preconditioner_calls'],iterations=e['iterations']) for e in all_edges],root/'operator_call_summary.csv')
    mechanism={r['component']:r.get('materially_supported',False) for r in ablations}
    combined=compare_component(selected_rows['POLY'],selected_rows['EQ_MSEC_RECYCLE'])
    singles=[compare_component(selected_rows['POLY'],selected_rows[f]).get('operator_call_reduction',float('-inf'))
             for f in ('EQ_POLY','EQ_MSEC','EQ_POLY_RECYCLE')]
    synergy=combined.get('accuracy_pass',False) and combined.get('operator_call_reduction',-np.inf)-max(singles)>=.10
    feasible=[r for r in comparisons if r.get('feasible') and r['strategy']!='POLY']
    regression_ok=all(r['passed'] for p in prepared for r in p['operator_regression'])
    tiny=checkpoint_load(cp/'tiny_validation.pkl',digest)
    scaling_ok=bool(tiny and tiny['passed']) and all(r['passed'] for p in prepared for r in p['equilibration_validation'])
    history_ok=all(p['history_audit']['qualified'] for p in prepared)
    def stable(key):
        selected=[r for r in probes if r['strategy']==key]
        return bool(selected) and all(r['passed'] for r in selected)
    feasible=[r for r in feasible if stable(r['candidate']) and regression_ok and scaling_ok and history_ok]
    feasible.sort(key=lambda r:(r['projected_network_cost'],r['median_marginal_edge_cost'],r['q90_edge_cost'],r['median_VJP_calls'],r['peak_RAM_bytes']))
    if forced_status: primary=forced_status
    elif feasible: primary='SCALABLE_ADJOINT_SOLVER_VALIDATED_READY_FOR_36EC_D'
    elif any(not e['accuracy_pass'] for e in all_edges if 'RECYCLE' in e['strategy']): primary='RECYCLED_KRYLOV_NUMERICAL_FAILURE'
    elif combined.get('accuracy_pass') and combined.get('operator_call_reduction',0)>=.2 and combined.get('operator_call_reduction',0)>=max(singles):
        primary='COMBINED_SOLVER_IMPROVED_BUT_NOT_FEASIBLE'
    elif mechanism.get('RECYCLE_GIVEN_POLY') or mechanism.get('RECYCLE_GIVEN_MSEC'): primary='RECYCLING_HELPFUL_BUT_INSUFFICIENT'
    elif mechanism.get('MULTISECANT'): primary='MULTISECANT_HELPFUL_BUT_INSUFFICIENT'
    elif mechanism.get('EQUILIBRATION'): primary='EQUILIBRATION_HELPFUL_BUT_INSUFFICIENT'
    else: primary='NO_SOLVER_ARCHITECTURE_IMPROVEMENT'
    recommendation='PROCEED_TO_36EC_D_ESTIMATING_FUNCTION_GEOMETRY' if feasible and not forced_status else 'REPAIR_DOMINANT_SOLVER_BOTTLENECK_BEFORE_COVARIANCE'
    ledger=[p['guard'] for p in prepared]
    for p in cp.glob('worker_guard_*.pkl'): ledger.extend(checkpoint_load(p,digest))
    counts={k:sum(r.get(k,0) for r in ledger) for k in ledger[0] if k!='blocked_calls'}
    counts['blocked_calls']=[a for r in ledger for a in r['blocked_calls']]
    counts.update(production_dimension=2460,dense_reference_dimension=16,confirmation_data_loaded=False,
        numerical_inverse_only=True,guard_scope='preparation operators and all persistent network-worker invocations; interrupted unsaved diagnostics excluded')
    atomic_json(counts,root/'computational_guard.json')
    selected_key=feasible[0]['candidate'] if feasible else None
    gates=dict(operator_regression=regression_ok,scaling=scaling_ok,
        multisecant_provenance=history_ok,
        preconditioner_stability=stable(selected_key) if selected_key else bool(probes) and all(r['passed'] for r in probes),
        solve_correctness=(all(e['accuracy_pass'] for e in all_edges if e['strategy']==selected_key) if selected_key else
            all(e['accuracy_pass'] for e in all_edges if e['strategy']!='POLY') and len(all_edges)>len(refs)),
        matrix_free=counts['dense_production_Jacobian_attempts']==0,
        computational_feasibility=bool(feasible),reusable_architecture=any(s['cache_builds']>=1 and s['observed_edges']>1 for s in setups if s['strategy']!='POLY'))
    decision=dict(primary_status=primary,recommendation=recommendation,selected_strategy=feasible[0]['candidate'] if feasible else None,
        EQUILIBRATION_MATERIALLY_SUPPORTED=bool(mechanism.get('EQUILIBRATION')),
        MULTISECANT_PRECONDITIONING_MATERIALLY_SUPPORTED=bool(mechanism.get('MULTISECANT')),
        KRYLOV_RECYCLING_MATERIALLY_SUPPORTED=bool(mechanism.get('RECYCLE_GIVEN_POLY') or mechanism.get('RECYCLE_GIVEN_MSEC')),
        COMBINATION_SYNERGY_SUPPORTED=bool(synergy),gates=gates)
    atomic_json(decision,root/'decision.json');atomic_csv([{**{k:v for k,v in decision.items() if k!='gates'},**gates}],root/'decision_summary.csv')
    future=[]
    for size in (20,80):
        d=5*size*size+3*size+size+size*(size-1)
        future.append(dict(Mx=size,p=5,state_dimension=d,companion_dimension=5*size,edges=size*(size-1),RHS=5*size*(size-1),
            one_T1000_trajectory_bytes=1000*(5*size)**2*8,krylov_40_vector_bytes=40*d*8,
            multisecant_40_two_matrix_bytes=2*d*40*8,recycle_k20_CU_bytes=2*d*20*8,
            type='current dimensions' if size==20 else 'structural projection; no exact runtime prediction'))
    atomic_csv(future,root/'future_scale_projection.csv')
    progression=[]
    for key in sorted(set(r['strategy'] for r in rhs)):
        for n in NETWORKS:
            network_edges=[e for e in panel(config) if e['network']==n]
            for index,edge in enumerate(network_edges):
                for r in rhs:
                    if r['strategy']==key and r['network']==n and r['target']==edge['target'] and r['source']==edge['source']:
                        progression.append(dict(network=n,strategy=key,edge_number=index+1,lag=r['lag'],
                            operator_calls=r['operator_calls'],iterations=r['iterations'],wall_seconds=r['wall_seconds']))
    atomic_csv(progression,root/'recycling_rhs_progression.csv')
    (root/'execution_report.md').write_text(report_text(decision,comparisons,ablations,prepared,setups),encoding='utf8')


def report_text(decision,comparisons,ablations,prepared,setups):
    text=['# Experiment 36EC-C execution report','',decision['primary_status'],'',decision['recommendation'],'',
        'A. Equilibration: see the isolated POLY -> EQ_POLY common-edge comparison and block-response dynamic ranges.']
    for a in ablations: text.append(json.dumps(a))
    text+=['','B. Historical secants are chronological, provenance-qualified only; no high-error pair was discarded.']
    for p in prepared:
        errors=[r['error'] for r in p['secant_quality']]
        text.append(f"Network {p['network']}: history qualified={p['history_audit']['qualified']}; "
                    f"median secant error={np.median(errors) if errors else 'unavailable'}, max={max(errors) if errors else 'unavailable'}.")
    text+=['','C. Multisecant selection, rank, SVD spectrum, setup cost, correction norm and stability are in '
            'multisecant_selection.json and multisecant_preconditioner_diagnostics.csv. Rejected candidates are not clipped.',
        '','D/E. Within-edge lags 1..5 and subsequent edge numbers are reported in recycling_rhs_progression.csv. '
        'Bootstrap is separated from subsequent marginal RHS; no cross-network recycling occurs.',
        '','F/G. Primary comparison (incomplete screened panels cannot pass the full-audit feasibility gate):']
    text.extend(json.dumps(r) for r in comparisons)
    text+=['','H. 380-edge projections use setup + bootstrap + 1900 * measured marginal RHS cost, '
        'rather than 380 times a cold first edge. The recorded sample may not represent all 380 edges.']
    text.extend(json.dumps(s) for s in setups)
    text+=['','I. For Mx=80, d=38640, companion dimension=400 and 31600 RHS. '
        'One float64 1000x400x400 trajectory is 1.28 GB; multiple Kalman/RTS caches remain the dominant memory concern. '
        'History and recycle storage scale as O(d*m) and O(d*k), Krylov vectors as O(d*40); '
        'the solver adds no multiple-direction trajectory arrays. Runtime is not extrapolated linearly in Mx.',
        '','J. '+decision['recommendation']+'. If feasibility fails, inspect marginal VJP calls, setup share, '
        'and memory before choosing stronger structured block factorization or reusable deflation. '
        'No automatic return to finite differences or dense LRVB.',
        '','Secant/Krylov overlap is optional and was not used for selection. '
        'The preconditioner is a numerical approximate inverse, not a covariance or posterior Hessian. '
        'No estimating-function perturbation, covariance/HAC, p-value, new center or inference metric was evaluated. '
        '36EC-D is documented only and was not executed.']
    return '\n'.join(text)+'\n'
