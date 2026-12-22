from src.utils.dntk38_environment import configure
configure()
import gc
import threading
import time
import unittest
import weakref
from types import SimpleNamespace

from src.stats.dntk38_workflow import Study


class Payload(dict):
    pass


class MemoryWorkflowTests(unittest.TestCase):
    def test_committed_payloads_released_before_reporting_and_next_single_job(self):
        refs = []
        calls = []
        reports = []
        def run(name, spec):
            gc.collect()
            self.assertFalse(any(ref() is not None for ref in refs))
            calls.append(name)
            value = Payload(completed=True)
            refs.append(weakref.ref(value))
            return value, {}
        executor = SimpleNamespace(workers=1, run=run, request_stop=lambda *args: None)
        progress = SimpleNamespace(phase=lambda *args: None, done=0)
        def report():
            gc.collect()
            self.assertFalse(any(ref() is not None for ref in refs))
            reports.append(progress.done)
        study = Study(None, {}, 'digest', executor, progress, report)
        study.batch([(str(i), {}) for i in range(12)], 'saved')
        self.assertEqual(calls, list(map(str, range(12))))
        self.assertEqual(reports, list(range(1, 13)))

    def test_two_worker_batch_does_not_duplicate_or_skip_jobs(self):
        lock = threading.Lock()
        calls = []
        def run(name, spec):
            time.sleep(.001)
            with lock:
                calls.append(name)
            return dict(completed=True), {}
        executor = SimpleNamespace(workers=2, run=run, request_stop=lambda *args: None)
        progress = SimpleNamespace(phase=lambda *args: None, done=0)
        Study(None, {}, 'digest', executor, progress).batch([(str(i), {}) for i in range(17)], 'saved')
        self.assertEqual(sorted(calls), sorted(map(str, range(17))))
        self.assertEqual(progress.done, 17)

    def test_incomplete_result_stops_without_submitting_next_job(self):
        calls = []
        stops = []
        def run(name, spec):
            calls.append(name)
            return dict(completed=False), {}
        executor = SimpleNamespace(workers=1, run=run, request_stop=lambda *args: stops.append(args))
        progress = SimpleNamespace(phase=lambda *args: None, done=0)
        with self.assertRaisesRegex(ValueError, 'Partial frozen-posterior'):
            Study(None, {}, 'digest', executor, progress).batch([('a', {}), ('b', {})], 'saved')
        self.assertEqual(calls, ['a'])
        self.assertEqual(len(stops), 1)


if __name__ == '__main__':
    unittest.main()
