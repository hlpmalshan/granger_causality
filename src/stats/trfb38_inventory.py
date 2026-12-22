"""38B inventory created before implementation; historical inputs stay read-only."""
from pathlib import Path
import json
import platform
import sys
import numpy as np
import scipy
import pandas as pd
import psutil
from src.stats.gp_moment_meg_support import file_hash
from src.utils.qshrink38_io import atomic_json, atomic_csv
from src.utils.edge_uq_experiment_support import configuration_digest

ROOT = Path('results/experiment_38b_trf_b')
PARENT = Path(r'G:\Learning Materials\results\experiment_38a_qshrink')
AUDIT = PARENT.parent/'posthoc_38a_qshrink_370107r2_convergence_audit'
GROOT = Path('results/experiment_37g_kernel_tempered_hybrid_gp')
STAGES = ('stage_0_inventory', 'stage_1_unit_tests', 'stage_2_hard_case',
          'stage_3_matched_trf', 'stage_4_q_revalidation', 'stage_5_optional_full_pipeline')


def data_record(network, replicate):
    name = f'data_{network}_{replicate}'
    if (PARENT/'artifacts'/(name+'.pkl')).exists():
        root = PARENT
    else:
        root, name = GROOT, f'CONF_data_{network}_{replicate}'
    cfg = json.loads((root/'experiment_config.json').read_text())
    path = root/'artifacts'/(name+'.pkl')
    if not path.exists():
        raise FileNotFoundError(path)
    return dict(network=network, replicate=replicate, root=str(root.resolve()), name=name,
                digest=configuration_digest(cfg), path=str(path.resolve()), SHA256=file_hash(path))


def inventory(root=ROOT):
    for folder in (*STAGES, 'artifacts', 'checkpoints', 'plots', 'logs', '_cache/resources', '_cache/logs'):
        (root/folder).mkdir(parents=True, exist_ok=True)
    marker = root/'historical_input_hashes.json'
    if marker.exists():
        hashes = json.loads(marker.read_text())
        for name, expected in hashes.items():
            if file_hash(name) != expected:
                raise ValueError('Historical input changed: '+name)
        return json.loads((root/STAGES[0]/'data_inventory.json').read_text())
    records = [data_record(n, r) for n in (370106, 370107, 370108) for r in range(3)]
    files = set()
    for record in records:
        path = Path(record['path'])
        files.update((path, path.with_suffix('.sha256.json'), Path(record['root'])/'experiment_config.json'))
    for folder, names in ((PARENT, ('experiment_config.json', 'terminal_status.json', 'frozen_screen_rule.json',
                                   'frozen_kernel.json', 'untouched_confirmation.csv', 'recommended_Q_method_for_38B.json')),
                          (AUDIT, ('audit_manifest.json', 'checkpoint_metrics.csv', 'source_wise_B_changes.csv',
                                   'edge_scores_and_screen.csv'))):
        files.update(folder/name for name in names)
    for method in ('Q_RAW', 'Q_FIX_010'):
        prefix = f'S4_{method}_370107r2_DENSE_fit'
        pointer = PARENT/'checkpoints'/(prefix+'.pkl.model.json')
        files.add(pointer)
        files.add(pointer.parent/json.loads(pointer.read_text())['state_file'])
        for iteration in (1100, 1200, 1300, 1400, 1500):
            files.update(pointer.parent.glob(f'{prefix}.iteration_{iteration:04d}_*.pkl'))
    sources = [p for p in Path('src').rglob('*.py') if not p.name.startswith('trfb38_')]
    hashes = {str(p.resolve()): file_hash(p) for p in sorted(files)}
    atomic_json(hashes, marker)
    atomic_json(records, root/STAGES[0]/'data_inventory.json')
    atomic_csv([dict(path=str(p), SHA256=file_hash(p)) for p in sorted(sources)], root/'source_manifest.csv')
    atomic_json(dict(python=sys.version, executable=sys.executable, numpy=np.__version__, scipy=scipy.__version__,
        pandas=pd.__version__, platform=platform.platform(), physical_RAM_bytes=psutil.virtual_memory().total,
        initial_available_RAM_bytes=psutil.virtual_memory().available, inner_threads=1), root/'environment.json')
    return records


def verify_history(root=ROOT):
    hashes = json.loads((root/'historical_input_hashes.json').read_text())
    sources = pd.read_csv(root/'source_manifest.csv')
    for name, expected in [*hashes.items(), *((r.path, r.SHA256) for r in sources.itertuples())]:
        if file_hash(name) != expected:
            raise ValueError('Historical non-interference failed: '+name)
    atomic_json(dict(passed=True, historical_inputs=len(hashes), original_sources=len(sources)),
                root/'historical_noninterference.json')


if __name__ == '__main__':
    print('Historical datasets:', len(inventory()))
