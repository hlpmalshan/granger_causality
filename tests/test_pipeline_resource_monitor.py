from pathlib import Path
from src.utils.scale84_environment import configure
configure()
import io
import json
import time
from unittest.mock import patch
import pandas as pd
import unittest
import tempfile
from src.utils.pipeline_resource_monitor import PipelineResourceMonitor, ProcessTreeSampler, aggregate_resource_sessions, gpu_snapshot, NA

class ResourceMonitorTests(unittest.TestCase):

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp_path = Path(temporary.name)

    def test_disabled_is_no_op(self):
        tmp_path = self.tmp_path
        path = tmp_path / 'disabled'
        with PipelineResourceMonitor(path, enabled=False) as monitor:
            with monitor.stage('NOT_RUN'):
                monitor.iteration(iteration=1)
        assert not path.exists() and monitor.thread is None

    def test_exception_flush_and_worker_no_sampler(self):
        tmp_path = self.tmp_path
        with self.assertRaisesRegex(RuntimeError, 'intentional'):
            with PipelineResourceMonitor(tmp_path, sample=False) as monitor:
                assert monitor.thread is None
                with monitor.stage('FIT', method='TEST'):
                    monitor.iteration(iteration=1, iteration_wall_seconds=0.01)
                    raise RuntimeError('intentional')
        assert pd.read_csv(tmp_path / 'stage_resource_summary.csv').last_status.iloc[0] == 'error'
        assert (tmp_path / 'session_summary.json').exists()

    def test_cpu_normalization_does_not_clamp_multicore(self):
        sampler = ProcessTreeSampler()
        sampler.previous = 10.0
        sampler.last_sample_cpu = 2.0
        sampler.logical = 8
        value = {'cpu_user_seconds': 5.0, 'cpu_system_seconds': 1.0, 'RSS_bytes': 1024, 'VMS_bytes': 2048, 'peak_RSS_bytes': 1024, 'io_available': False}
        with patch.object(sampler, '_collect', return_value=value), patch('src.utils.pipeline_resource_monitor.time.perf_counter', return_value=12.0):
            row = sampler.sample()
        assert row['raw_process_tree_CPU_percent'] == 200
        assert row['normalized_CPU_percent'] == 25
        assert row['CPU_core_equivalents'] == 2
        assert row['read_bytes'] == NA

    def test_exited_child_final_cpu_is_retained(self):
        sampler = ProcessTreeSampler()
        before = sampler.total['cpu_user_seconds']
        value = {'pid': 9999999, 'create_time': 12.0, 'cpu_user_seconds': 3.0, 'cpu_system_seconds': 2.0, 'read_bytes': 100}
        sampler.final_process(value)
        assert sampler.total['cpu_user_seconds'] == before + 3
        sampler.final_process(value)
        assert sampler.total['cpu_user_seconds'] == before + 3

    def test_forced_stage_snapshot_does_not_consume_sample_cpu(self):
        sampler = ProcessTreeSampler()
        sampler.last_sample_cpu = 2.0
        sampler.previous = 10.0

        def collect():
            return {'cpu_user_seconds': 5.0, 'cpu_system_seconds': 1.0, 'RSS_bytes': 1, 'VMS_bytes': 1, 'peak_RSS_bytes': 1, 'io_available': False}
        with patch.object(sampler, '_collect', side_effect=collect), patch('src.utils.pipeline_resource_monitor.time.perf_counter', return_value=12.0):
            sampler._collect()
            assert sampler.sample()['raw_process_tree_CPU_percent'] == 200

    def test_gpu_unavailable_is_explicit(self):
        with patch('src.utils.pipeline_resource_monitor.shutil.which', return_value=None):
            row = gpu_snapshot()
        assert row['gpu_available'] is False and row['GPU_utilization_percent'] == NA

    def test_coordinator_sampling_and_empty_iteration_aggregation(self):
        tmp_path = self.tmp_path
        with PipelineResourceMonitor(tmp_path / 'resources/coordinator', sampling_interval=0.01, heartbeat_seconds=100) as monitor:
            with monitor.stage('RUN'):
                with monitor.stage('METHOD_WORK_UNIT', network=1, replicate=0, method='TEST'):
                    with monitor.timer('FIT/KALMAN_FILTER', network=1, replicate=0, method='TEST'):
                        deadline=time.monotonic()+5
                        while monitor.sample_count<2 and time.monotonic()<deadline:
                            time.sleep(.02)
        result = aggregate_resource_sessions(tmp_path)
        assert len(result['samples']) > 0
        assert not len(pd.read_csv(tmp_path / 'iteration_timing.csv'))
        row = result['stages'].query("stage == 'FIT/KALMAN_FILTER'").iloc[0]
        assert row.number_resource_samples > 0
        assert pd.read_csv(tmp_path / 'method_resource_summary.csv').wall_seconds.iloc[0] > 0

    def test_progress_updates_one_line(self):
        tmp_path = self.tmp_path
        from src.utils.scale84_progress import Scale84Progress
        stream = io.StringIO()
        with Scale84Progress(tmp_path, stream=stream) as progress:
            progress.set('working', 2)
            progress.set('working more', 3)
        value = stream.getvalue()
        assert value.count('\n') == 1 and value.count('\r') >= 3
