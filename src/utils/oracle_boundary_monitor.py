"""37I adapter: reuse the monitor with the established Windows commit retry.

Only the shared live-status publisher needs replacement retries: a coordinator
reader can briefly hold the destination open on Windows. The historical
monitor source and all numerical operations remain untouched.
"""
import os
from src.utils.pipeline_resource_monitor import PipelineResourceMonitor
from src.utils.gp_nonvar_io import atomic_json


class OracleResourceMonitor(PipelineResourceMonitor):
    def _publish(self):
        if self.status_path and not self.follow_status and self.enabled:
            atomic_json({**self._context(),'worker_pid':os.getpid(),
                'worker_create_time':self.self_process.create_time(),'active':True},self.status_path)

    def finalize(self):
        if self.finalized:
            return
        status_path=self.status_path
        publish=bool(self.enabled and status_path and not self.follow_status)
        if publish:
            self.status_path=None
        try:
            super().finalize()
        finally:
            self.status_path=status_path
        if publish:
            atomic_json({'active':False,'worker_pid':os.getpid(),'session_id':self.session_id},status_path)
