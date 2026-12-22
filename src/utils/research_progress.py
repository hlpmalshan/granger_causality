"""Dependency-free terminal progress with resumable counts and honest ETA."""
import sys
import threading
import time


def duration(seconds):
    if seconds is None:
        return "estimating"
    seconds = max(0, int(seconds))
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return (f"{days}d " if days else "") + f"{hours:02}:{minutes:02}:{seconds:02}"


class Progress:
    def __init__(self, label, total, initial=0, seconds_per_unit=None, workers=1,
                 stream=None, interval=10):
        self.label, self.total, self.done = label, total, initial
        self.initial, self.rate, self.workers = initial, seconds_per_unit, max(1, workers)
        self.stream = stream or sys.stderr
        self.interval = interval
        self.start = time.monotonic()
        self.stop = threading.Event()
        self.lock = threading.Lock()

    def render(self):
        with self.lock:
            elapsed = time.monotonic() - self.start
            fresh = self.done - self.initial
            eta = ((self.total-self.done)*elapsed/fresh if fresh else
                   (self.total-self.done)*self.rate/self.workers-elapsed if self.rate is not None else None)
            if eta is not None and eta < 0 and self.done < self.total:
                eta = None
            if self.done >= self.total:
                eta = 0
            fraction = self.done/max(self.total, 1)
            filled = min(24, int(24*fraction))
            text = (f"{self.label} [{'#'*filled}{'-'*(24-filled)}] {self.done}/{self.total} "
                    f"({fraction:.0%}) | elapsed {duration(elapsed)} | ETA {duration(eta)}")
            self.stream.write(("\r" if self.stream.isatty() else "") + text +
                              ("\033[K" if self.stream.isatty() else "\n"))
            self.stream.flush()

    def _heartbeat(self):
        while not self.stop.wait(self.interval):
            self.render()

    def __enter__(self):
        self.render()
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.thread.start()
        return self

    def update(self, count=1):
        with self.lock:
            self.done += count
        self.render()

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
        self.render()
        if self.stream.isatty():
            self.stream.write("\n")
