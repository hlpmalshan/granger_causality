"""Foreground single-line progress for hidden, persistent Windows workers."""
import json
import shutil
import sys
import threading
import time
from src.utils.research_progress import duration


class WorkerProgress:
    def __init__(self,path,label,stream=None,interval=2):
        self.path,self.label=path,label
        self.stream=stream or sys.stderr;self.interval=interval
        self.start=time.monotonic();self.stop=threading.Event();self.last_width=0;self.last_key=None

    def render(self):
        try: state=json.loads(self.path.read_text())
        except (FileNotFoundError,ValueError,OSError): state={}
        elapsed=time.monotonic()-self.start
        stage=state.get('stage','worker_setup')
        network=state.get('network','');method=state.get('strategy','')
        label=f"{network} {method}" if network else self.label
        if stage=='solve':
            done=state.get('iterations',0);cap=state.get('iteration_cap',400)
            fraction=min(done/max(cap,1),1.);width=12;filled=int(width*fraction)
            computational=state.get('wall_seconds',0.)
            eta=(cap-done)*computational/done if done else None
            prefix=f"{label} lag {state.get('lag','?')} [{'#'*filled}{'-'*(width-filled)}] {done}/{cap}"
            suffix=f" | elapsed {duration(elapsed)} | cap ETA {duration(eta)}"
            key=(stage,network,method,state.get('target'),state.get('source'),state.get('lag'),done)
        else:
            prefix=f'{label} {stage.replace("_"," ")}'
            suffix=f' | elapsed {duration(elapsed)}'
            key=(stage,network,method)
        line=prefix+suffix
        if self.stream.isatty():
            columns=max(30,shutil.get_terminal_size(fallback=(120,24)).columns)
            if len(line)>=columns:
                line=prefix[:max(columns-1-len(suffix),0)]+suffix
            line=line[:columns-1]
            self.stream.write('\r'+line+' '*max(0,min(self.last_width,columns-1)-len(line)))
            self.last_width=len(line)
        elif self.last_key!=key:
            self.stream.write(line+'\n')
        self.last_key=key;self.stream.flush()

    def heartbeat(self):
        while not self.stop.wait(self.interval): self.render()

    def __enter__(self):
        self.render();self.thread=threading.Thread(target=self.heartbeat,daemon=True);self.thread.start();return self

    def __exit__(self,*args):
        self.stop.set();self.thread.join();self.render()
        if self.stream.isatty(): self.stream.write('\n');self.stream.flush()
