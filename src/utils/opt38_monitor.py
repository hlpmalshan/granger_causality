"""Best-effort local profiling; the supervisor independently enforces limits."""
import time
from src.utils.bq38_monitor import NuisanceMonitor


class OptimizationMonitor(NuisanceMonitor):
    def __init__(self,*args,publish_interval=5.,**kwargs):
        self.publish_interval=publish_interval
        self.last_publication=-float('inf')
        self.telemetry_seconds=0.
        self.monitor_writes=0
        self.monitor_write_attempts=0
        self.telemetry_errors=0
        super().__init__(*args,**kwargs)

    def _publish(self):
        now=time.perf_counter()
        if now-self.last_publication>=self.publish_interval:
            self.last_publication=now
            try:
                return super()._publish()
            except Exception as error:
                self.telemetry_errors+=1
                if self.telemetry_errors==1:
                    print('38A-OPT optional live context unavailable: '+str(error),flush=True)

    def _write_live_status(self,value):
        start=time.perf_counter()
        self.monitor_write_attempts+=1
        try:
            result=super()._write_live_status(value)
            self.monitor_writes+=int(bool(result))
            return result
        except Exception as error:
            self.telemetry_errors+=1
            if self.telemetry_errors==1:
                print('38A-OPT optional live telemetry deferred: '+str(error),flush=True)
            return False
        finally:
            self.telemetry_seconds+=time.perf_counter()-start

    def _event(self,value):
        try:
            return super()._event(value)
        except OSError as error:
            self.telemetry_errors+=1
            print('38A-OPT optional resource event deferred: '+str(error),flush=True)

    def flush(self):
        start=time.perf_counter()
        try:
            return super().flush()
        except OSError as error:
            self.telemetry_errors+=1
            print('38A-OPT optional profiling flush failed: '+str(error),flush=True)
        finally:
            self.telemetry_seconds+=time.perf_counter()-start

    def finalize(self):
        try:
            return super().finalize()
        except OSError as error:
            self.telemetry_errors+=1
            print('38A-OPT optional profiler finalization failed: '+str(error),flush=True)
