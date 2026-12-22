"""One updating terminal line; resource heartbeats also go to a durable log."""
import json
from pathlib import Path
import shutil
import sys
import threading
import time
from src.utils.research_progress import duration


class Scale84Progress:
    def __init__(self,root,total=30,stream=None):
        self.root=Path(root)
        self.total,self.done=total,0
        self.stream=stream if stream is not None else sys.stderr
        self.started=time.monotonic()
        self.task="preparing 37H"
        self.resources=""
        self.width=0
        self.lock=threading.Lock()
        self.stop=threading.Event()

    def set(self,task,done=None):
        with self.lock:
            self.task=str(task)
            if done is not None:
                self.done=done
        self.render()

    def heartbeat(self,row):
        with self.lock:
            self.resources=f" CPU {row.get('CPU_core_equivalents',0):.1f} cores RAM {row.get('RSS_bytes',0)/2**30:.2f}GiB"
        path=self.root/"logs/resource_heartbeats.jsonl"
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("a",encoding="utf8") as handle:
            handle.write(json.dumps(row,allow_nan=False)+"\n")
        self.render()

    def render(self):
        with self.lock:
            columns=max(40,shutil.get_terminal_size(fallback=(140,24)).columns)-1
            filled=int(14*min(1,self.done/max(self.total,1)))
            prefix=f"37H [{'#'*filled}{'-'*(14-filled)}] {self.done}/{self.total} "
            suffix=f"{self.resources} | {duration(time.monotonic()-self.started)}"
            line=(prefix+self.task[:max(0,columns-len(prefix)-len(suffix))]+suffix)[:columns]
            self.stream.write("\r"+line+" "*max(0,min(self.width,columns)-len(line)))
            self.stream.flush()
            self.width=len(line)

    def _loop(self):
        while not self.stop.wait(1.):
            self.render()

    def __enter__(self):
        self.render()
        self.thread=threading.Thread(target=self._loop,name="37H-progress",daemon=True)
        self.thread.start()
        return self

    def __exit__(self,*error):
        self.stop.set()
        self.thread.join(timeout=2)
        self.render()
        self.stream.write("\n")
        self.stream.flush()
