"""37I's single updating terminal line; all detailed output belongs in logs."""
import json
import shutil
import sys
import threading
import time
from src.utils.research_progress import duration


class OracleProgress:
    def __init__(self,root,stream=None):
        self.root=root
        self.stream=stream if stream is not None else sys.stderr
        self.done=0
        self.task='verifying historical inputs'
        self.resource=''
        self.started=time.monotonic()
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
            self.resource=f" CPU {row.get('CPU_core_equivalents',0):.1f} RAM {row.get('RSS_bytes',0)/2**30:.2f}GiB"
        with (self.root/'logs/resource_heartbeats.jsonl').open('a',encoding='utf8') as handle:
            handle.write(json.dumps(row,allow_nan=False)+'\n')
        self.render()

    def render(self):
        with self.lock:
            columns=max(50,shutil.get_terminal_size(fallback=(145,24)).columns)-1
            n=int(12*min(self.done/6,1))
            prefix=f"37I [{'#'*n}{'-'*(12-n)}] {self.done}/6 phases "
            suffix=self.resource+' | '+duration(time.monotonic()-self.started)
            line=(prefix+self.task[:max(0,columns-len(prefix)-len(suffix))]+suffix)[:columns]
            self.stream.write('\r'+line+' '*max(0,min(self.width,columns)-len(line)))
            self.stream.flush()
            self.width=len(line)

    def _loop(self):
        while not self.stop.wait(1.):
            self.render()

    def __enter__(self):
        self.render()
        self.thread=threading.Thread(target=self._loop,daemon=True)
        self.thread.start()
        return self

    def __exit__(self,*error):
        self.stop.set()
        self.thread.join(timeout=2)
        self.render()
        self.stream.write('\n')
        self.stream.flush()
