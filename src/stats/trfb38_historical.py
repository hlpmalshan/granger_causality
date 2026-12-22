"""Read-only q2 checkpoint benchmarks on the unchanged historical hard case."""
import json
import numpy as np
from src.stats.trfb38_inventory import PARENT
from src.stats.trfb38_metrics import network_metrics, total_response, curve_metrics
from src.stats.trfb38_identifiability import local_geometry
from src.stats.latent_checkpoint_audit import parameter_changes, edge_stability, support_stability
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.utils.qshrink38_io import unit, atomic_csv


def historical_reference(root, digest, config, data):
    def calculate():
        rows, geometry, source_changes, rankings = [], [], [], {}
        rule = json.loads((root/'frozen_screen_rule.json').read_text())
        for q in config['Q_rules']:
            prefix = f'S4_{q}_370107r2_DENSE_fit'
            pointer = PARENT/'checkpoints'/(prefix+'.pkl.model.json')
            record = json.loads(pointer.read_text())
            previous = None
            for iteration in (1100, 1200, 1300, 1400, 1500, 1600):
                matches = sorted(pointer.parent.glob(f'{prefix}.iteration_{iteration:04d}_*.pkl'))
                path = pointer.parent/record['state_file'] if iteration == record['iteration'] else matches[0]
                if iteration != record['iteration'] and len(matches) != 1:
                    raise ValueError('Ambiguous historical checkpoint')
                model = load_model(path, record['configuration_digest'])
                model.attach_monitor(None, '38B_READONLY_Q2')
                raw = model.smooth(data['y'], data['u'], model.A_mean_matrices_)
                stats = raw['sufficient_statistics']; moments = stats['raw_moments']
                A, B = np.asarray(model.A_mean_matrices_), np.asarray(model.B_matrices)
                row, scores, screen, _ = network_metrics(A, model.alpha_mean_, model.Q, data, config, stats, rule)
                row.update(stage='HISTORICAL_Q2', network=370107, replicate=2, q_method=q, method='IND-DENSE',
                    B_RMSE=float(np.sqrt(np.mean((B-data['B'])**2))), **model.history_[-1])
                row['single_step_A_relative_change'] = model.history_[-1]['A_relative_change']
                row['single_step_B_relative_change'] = model.history_[-1]['B_relative_change']
                rankings[f'{q}_{iteration}'] = dict(scores=scores, screen=screen)
                true_H, estimated_H = total_response(data['A'], data['B']), total_response(A, B)
                row['H_u_NRMSE'] = float(np.mean([curve_metrics(estimated_H[:, i], true_H[:, i])['NRMSE'] for i in range(20)]))
                if previous is not None:
                    change, sources = parameter_changes(A, previous['A'], B, previous['B'], data['B'])
                    row.update(**change, **support_stability(screen, previous['screen'], ~np.eye(20, dtype=bool)),
                        change_window='100 iterations', reference_iteration=previous['iteration'])
                    for score in scores:
                        row.update({score+'_'+k:v for k,v in edge_stability(scores[score], previous['scores'][score],
                            ~np.eye(20, dtype=bool), 20).items()})
                    rows.append(row)
                    source_changes.extend(dict(iteration=iteration, q_method=q, **s) for s in sources)
                    geometry.extend(dict(iteration=iteration, network=370107, replicate=2, q_method=q, **entry) for entry in
                        local_geometry(moments, raw['smoother']['x_smooth'][:-1], moments['U'][1:], 20, geometry='historical_q2_posterior'))
                previous = dict(iteration=iteration, A=A.copy(), B=B.copy(), scores=scores, screen=screen)
        return dict(rows=rows, geometry=geometry, source_changes=source_changes, rankings=rankings)
    value = unit(root, digest, 'HISTORICAL_q2_reference', calculate)
    for key, name in (('rows', 'historical_q2_checkpoint_metrics'), ('geometry', 'historical_q2_identifiability'),
                      ('source_changes', 'historical_q2_source_B_changes')):
        atomic_csv(value[key], root/'stage_2_hard_case'/(name+'.csv'))
    return value
