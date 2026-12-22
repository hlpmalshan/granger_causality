"""In-place terminal progress without changing historical experiment utilities."""
import re
import shutil
from src.utils.research_progress import Progress as HistoricalProgress,duration


class Progress(HistoricalProgress):
    def __init__(self,*args,heartbeat=True,**kwargs):
        super().__init__(*args,**kwargs)
        self.heartbeat_enabled = heartbeat
        self.last_width = 0
        self.last_logged_count = None

    def _heartbeat(self):
        if self.heartbeat_enabled:
            super()._heartbeat()

    def render(self):
        import time
        with self.lock:
            elapsed = time.monotonic()-self.start
            fresh = self.done-self.initial
            eta = ((self.total-self.done)*elapsed/fresh if fresh else
                   (self.total-self.done)*self.rate/self.workers-elapsed if self.rate is not None else None)
            if eta is not None and eta<0 and self.done<self.total:
                eta = None
            if self.done>=self.total:
                eta = 0
            fraction = self.done/max(self.total,1)
            filled = min(24,int(24*fraction))
            line = (f"{self.label} [{'#'*filled}{'-'*(24-filled)}] {self.done}/{self.total} "
                    f"| elapsed {duration(elapsed)} | ETA to cap {duration(eta)}")
            if self.stream.isatty():
                columns = max(30,shutil.get_terminal_size(fallback=(120,24)).columns)
                if len(line)>=columns:
                    number = re.search(r"\b\d{6}\b",self.label)
                    label = f"network {number.group()}" if number else self.label
                    width = 12 if columns<110 else 20
                    suffix = f" {self.done}/{self.total} | elapsed {duration(elapsed)} | cap ETA {duration(eta)}"
                    room = max(0,columns-1-len(suffix)-width-4)
                    small_filled = min(width,int(width*fraction))
                    line = f"{label[:room]} [{'#'*small_filled}{'-'*(width-small_filled)}]"+suffix
                line = line[:columns-1]
                self.stream.write("\r"+line+" "*max(0,min(self.last_width,columns-1)-len(line)))
                self.last_width = len(line)
            elif self.last_logged_count != self.done:
                # A pipe/log has no cursor to update. Log only actual count
                # changes, never the identical ten-second heartbeat repeatedly.
                self.stream.write(line+"\n")
            self.last_logged_count = self.done
            self.stream.flush()
