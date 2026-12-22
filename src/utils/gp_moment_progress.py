"""One terminal line for the entire 37C run; workers write to log files."""
import shutil
import threading
import time
import sys
from src.utils.research_progress import duration


class SingleLineProgress:
    def __init__(self, total=48, stream=None, interval=1.):
        self.total, self.done = total, 0
        self.stream = stream if stream is not None else sys.stderr
        self.interval, self.started = interval, time.monotonic()
        self.task, self.width = "preparing 37C", 0
        self.lock, self.stop = threading.Lock(), threading.Event()

    def set(self, task, done=None):
        with self.lock:
            self.task = str(task)
            if done is not None:
                self.done = done
        self.render()

    def render(self):
        with self.lock:
            columns = max(30, shutil.get_terminal_size(fallback=(120, 24)).columns)-1
            fraction = min(1., self.done/max(self.total, 1))
            filled = int(16*fraction)
            prefix = f"37C [{'#'*filled}{'-'*(16-filled)}] {self.done}/{self.total} fits "
            suffix = f" | {duration(time.monotonic()-self.started)}"
            room = max(0, columns-len(prefix)-len(suffix))
            line = (prefix+self.task[:room]+suffix)[:columns]
            self.stream.write("\r"+line+" "*max(0, min(self.width, columns)-len(line)))
            self.stream.flush()
            self.width = len(line)

    def _heartbeat(self):
        while not self.stop.wait(self.interval):
            self.render()

    def __enter__(self):
        self.render()
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *error):
        self.stop.set()
        self.thread.join()
        self.render()
        self.stream.write("\n")
        self.stream.flush()
