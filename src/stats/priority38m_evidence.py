"""Read-only scientific evidence, prospective panel and capped-fit triage."""
import itertools
import json
import math
import statistics
from pathlib import Path

from src.stats.plik38_support import ID, ident, edge_key, unit, freeze_panels
from src.utils.qshrink38_io import atomic_json, atomic_csv


def select_panel(panels):
    """Nearest three rank candidates to mild/median/severe; maximize diversity.

    Only the frozen 38L L0 delta and identifiers enter selection. Within the
    small candidate neighborhoods, maximize distinct networks, rho and targets;
    then minimize distance from the desired ranks, then lexicographic IDs.
    A previously frozen matched control is mandatory.
    """
    rows = sorted((r for r in panels['missed'] if r['control_available']),
                  key=lambda r: (r['fixed_38L_loglik_delta'], ident(r)))
    if len(rows) < 3:
        raise ValueError('Priority screen requires three eligible missed edges')
    anchors = (len(rows)-1, (len(rows)-1)/2, 0)
    pools = [sorted(range(len(rows)), key=lambda i: (abs(i-a), ident(rows[i])))[:3] for a in anchors]
    def score(indices):
        chosen = [rows[i] for i in indices]
        return (-len({r['network_seed'] for r in chosen}),
                -len({r['rho_u'] for r in chosen}),
                -len({r['target'] for r in chosen}),
                sum(abs(i-a) for i, a in zip(indices, anchors)),
                tuple(ident(r) for r in chosen))
    indices = min((v for v in itertools.product(*pools) if len(set(v)) == 3), key=score)
    selected = []
    for label, index in zip(('MILD', 'MEDIAN', 'SEVERE'), indices):
        row = rows[index]
        control = next(r for r in panels['retained']
                       if all(r[n] == row[n] for n in ('network_seed', 'replicate', 'rho_u', 'target'))
                       and r['source'] == row['control_source']
                       and r['matched_missed_source'] == row['source'])
        selected.extend([dict(row, priority_label=label, selection_rank=index),
                         dict(control, priority_label=label, selection_rank=index)])
    return selected


def freeze_priority(root):
    root = Path(root)
    panels = freeze_panels(root)
    selected = select_panel(panels)
    value = dict(strategy='DECISION_FIRST_GATED_PROFILE',
                 priority_panel_rule='38L L0 sorted ascending; nearest three rank candidates to MILD=n-1, MEDIAN=(n-1)/2, SEVERE=0; maximize distinct network_seed, rho_u, target, then minimize rank distance, then network_seed/replicate/rho_u/target/source; existing matched controls only',
                 priority_panel_members=selected, selection_uses_38M_outcomes=False,
                 complete_data_gate_threshold=.5, complete_truth_alpha_min=.75,
                 complete_truth_loss_max=2., gate_is_pragmatic_not_formal=True,
                 alpha_endpoint_grid=[0., 1.], priority_starts=['IND_START', 'TRUTH_NEAR_START'],
                 saved_start_labels=['S0_IND', 'S2_TRUTH'], truth_favored_threshold=2.,
                 attenuation_favored_threshold=-2., majority_gate=2/3,
                 full_L1_deferred=True, full_L2_deferred=True, T_sensitivity_deferred=True,
                 missing_endpoint_policy='unreliable, never ambiguous or truth-favored',
                 mixed_gate_policy='stop inconclusive; no automatic L1/L2/T work',
                 refinement_policy='explicit priority-refine only after Gate C; nearest converged endpoint initial state for each new alpha; both original starts at each newly winning grid maximum until verified',
                 triage_rule='last30: numerical stall if all relative likelihood and parameter changes <=1e-14; damping limited if >=half gamma<1 or >5 likelihood sign reversals; progressing if median relative likelihood >=1e-7; flat parameter drift if median likelihood<1e-7 and median parameter>=1e-6; otherwise OTHER',
                 no_retained_L1_policy='report unavailable; never fit a new retained L1 merely for triage')
    path = root / 'priority_execution_config.json'
    if path.exists():
        # Frozen historical controls include NaN L0 deltas; compare canonical JSON.
        if json.dumps(json.loads(path.read_text()), sort_keys=True) != json.dumps(value, sort_keys=True):
            raise ValueError('Priority selection/configuration changed')
    else:
        atomic_json(value, path)
        atomic_csv(selected, root / 'priority_l3_edge_panel.csv')
    return value


def evidence(root, digest):
    panels = freeze_panels(root)
    rows = []
    for item in panels['missed'] + panels['retained']:
        prefix = 'PROFILE_' + edge_key(item) + '_T1000_PRIMARY_L'
        l0, complete = unit(root, digest, prefix+'0'), unit(root, digest, prefix+'4')
        if l0 is None or complete is None:
            raise ValueError('P0 requires saved L0 and complete profiles; no automatic recomputation')
        a, b = l0['summary'], complete['summary']
        if not b['reliable']:
            raise ValueError('Complete-data profile is not reliable')
        row = {n: item[n] for n in ID}
        row.update(edge_kind=item['edge_kind'], matched_missed_source=item['matched_missed_source'],
                   L0_alpha_hat=a['alpha_hat_refined'], L0_truth_loss=a['truth_loss'],
                   L0_likelihood_alignment=a['likelihood_alignment'], L0_reliable=a['reliable'],
                   COMPLETE_alpha_hat=b['alpha_hat_refined'], COMPLETE_truth_loss=b['truth_loss'],
                   COMPLETE_profile_classification=b['profile_classification'],
                   COMPLETE_curvature=b['profile_curvature'], COMPLETE_W2=b['W2'],
                   complete_truth_supported=b['alpha_hat_refined'] >= .75 and b['truth_loss'] <= 2.)
        rows.append(row)
    missed = [r for r in rows if r['edge_kind'] == 'MISSED']
    fraction = sum(r['complete_truth_supported'] for r in missed)/len(missed)
    gate = dict(HISTORICAL_MISSED_EDGES=len(missed), COMPLETE_DATA_TRUTH_SUPPORT_FRACTION=fraction,
                COMPLETE_DATA_TRUTH_SUPPORTED=sum(r['complete_truth_supported'] for r in missed),
                PRIORITY_L3_SCREEN_OPENED=fraction >= .5,
                EARLY_DIAGNOSIS=None if fraction >= .5 else 'FINITE_SAMPLE_COMPLETE_DATA_LIMITATION')
    atomic_csv(rows, Path(root) / 'priority_existing_evidence_summary.csv')
    return gate


def inventory(root, digest):
    root = Path(root)
    work = json.loads((root/'work_manifest.json').read_text())
    existing = {p.stem for p in (root/'artifacts').glob('*.pkl')}
    phases = {}
    for j in work:
        d = phases.setdefault(j['phase'], dict(completed=0, required=0))
        d['required'] += 1
        d['completed'] += j['name'] in existing
    fits = []
    for name in sorted(n for n in existing if n.startswith('FIT_') and '_L1_' in n):
        value = unit(root, digest, name)
        fits.append((name, value))
    partial = [p.parent.name for p in (root/'checkpoints').glob('*/model.pkl.model.json')
               if p.parent.name not in existing]
    return dict(existing_completed_work_units=sum(j['name'] in existing for j in work),
                existing_incomplete_work_units=sum(j['name'] not in existing for j in work),
                partially_completed_fits=partial, phases=phases,
                L1_completed_fits=len(fits), L1_converged=sum(v['row']['converged'] for _, v in fits),
                L1_max_iteration_capped=sum(v['row']['profile_status']=='L1_MAXITER_REACHED' for _, v in fits)), fits


def triage_class(history):
    if not history:
        return 'OTHER'
    relative = [r['relative_likelihood_change'] for r in history]
    parameter = [r['nuisance_relative_change'] for r in history]
    increments = [r['observed_loglik']-r['previous_observed_loglik'] for r in history]
    if max(relative+parameter) <= 1e-14:
        return 'NUMERICAL_STALL'
    reversals = sum(a*b < 0 for a, b in zip(increments, increments[1:]))
    if sum(r['gamma'] < 1 for r in history) >= len(history)/2 or reversals > 5:
        return 'OSCILLATORY_OR_DAMPING_LIMITED'
    if statistics.median(relative) >= 1e-7:
        return 'STILL_PROGRESSING_AT_100'
    if statistics.median(parameter) >= 1e-6:
        return 'LIKELIHOOD_FLAT_PARAMETER_DRIFT'
    return 'OTHER'


def triage(root, fits, selected):
    summaries, trajectories, statuses, full_history = [], [], [], []
    priority_ids = {ident(r)+(r['edge_kind'],) for r in selected}
    capped = []
    for name, value in fits:
        row, result = value['row'], value['result']
        cap = row['profile_status']=='L1_MAXITER_REACHED'
        statuses.append(dict(fit=name, **{n: row[n] for n in ID}, edge_kind=row['edge_kind'],
                             alpha=row['alpha'], n_iterations=row['n_iterations'],
                             converged=row['converged'],
                             termination_reason='MAXITER_100' if cap else row['profile_status'],
                             PROFILE_STATUS='NONCONVERGED_MAXITER' if cap else row['profile_status'],
                             best_accepted_loglik=result['observed_loglik'],
                             final_observed_loglik=result['history'][-1]['observed_loglik'] if result['history'] else None,
                             spectral_radius=row['spectral_radius']))
        if cap:
            capped.append((name, value))
            full_history.extend(dict(fit=name, **h) for h in result['history'])
    for kind in ('MISSED', 'RETAINED'):
        choices = [(n, v) for n, v in capped if v['row']['edge_kind']==kind]
        if not choices:
            summaries.append(dict(edge_kind=kind, status='UNAVAILABLE_NO_SAVED_CAPPED_FIT',
                                  classification='UNASSESSED', fit=None))
            continue
        name, value = min(choices, key=lambda pair: (
            ident(pair[1]['row'])+(kind,) not in priority_ids,
            ident(pair[1]['row']), pair[1]['row']['alpha'], pair[0]))
        tail = value['result']['history'][-30:]
        summaries.append(dict(edge_kind=kind, status='ANALYZED_SAVED_FIT',
                              classification=triage_class(tail), fit=name))
        trajectories.extend(dict(fit=name, edge_kind=kind,
                                 likelihood_increment=h['observed_loglik']-h['previous_observed_loglik'],
                                 **h) for h in tail)
    classes = [r['classification'] for r in summaries]
    if classes == ['STILL_PROGRESSING_AT_100']*2:
        action = 'Recommend a larger cap for future L1 only; full queue remains deferred'
    elif 'OSCILLATORY_OR_DAMPING_LIMITED' in classes:
        action = 'Inspect constrained EM/damping geometry before more L1 computation'
    elif 'LIKELIHOOD_FLAT_PARAMETER_DRIFT' in classes:
        action = 'Inspect convergence geometry; do not increase caps automatically'
    else:
        action = 'No global cap change; unavailable representative stays unassessed; full L1 deferred'
    atomic_csv(statuses, Path(root)/'priority_l1_fit_status.csv')
    atomic_csv(full_history, Path(root)/'priority_l1_capped_trajectories.csv')
    atomic_csv(trajectories, Path(root)/'l1_convergence_triage.csv')
    atomic_json(dict(representatives=summaries, recommended_action=action,
                     exactly_two_requested_slots=True, new_fits_run=0), Path(root)/'l1_convergence_triage_summary.json')
    return dict(representatives=summaries, recommended_action=action)
