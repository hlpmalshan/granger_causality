"""37F uses 37C's single heartbeat and one physical terminal line."""
import shutil
import time
from src.utils.gp_moment_progress import SingleLineProgress
from src.utils.research_progress import duration


class MultiscoreProgress(SingleLineProgress):
    def __init__(self, total=1233, **kwargs):
        super().__init__(total=total, **kwargs)
        self.task = "preparing 37F"

    def render(self):
        with self.lock:
            columns = max(8, shutil.get_terminal_size(fallback=(120, 24)).columns)-1
            fraction = min(1., self.done/max(self.total, 1))
            filled = int(16*fraction)
            prefix = f"37F [{'#'*filled}{'-'*(16-filled)}] {self.done}/{self.total} "
            suffix = f" | {duration(time.monotonic()-self.started)}"
            room = max(0, columns-len(prefix)-len(suffix))
            task = self.task
            if len(task) > room:
                left = room//2
                task = (task[:left]+"~"+task[-(room-left-1):]) if room >= 5 else task[-room:] if room else ""
            line = (prefix+task+suffix)[:columns]
            self.stream.write("\r"+line+" "*max(0, min(self.width, columns)-len(line)))
            self.stream.flush()
            self.width = len(line)
