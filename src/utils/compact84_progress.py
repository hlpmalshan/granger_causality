"""37K's one-line progress display, reusing the validated display lifecycle."""
import shutil
import time
from src.utils.scale84_progress import Scale84Progress
from src.utils.research_progress import duration


class ProductionProgress(Scale84Progress):
    def __init__(self,root,stream=None):
        super().__init__(root,total=27,stream=stream)
        self.task='37K preflight'

    def render(self):
        with self.lock:
            columns=max(45,shutil.get_terminal_size(fallback=(150,24)).columns)-1
            filled=int(14*min(1,self.done/max(self.total,1)))
            prefix=f"37K [{'#'*filled}{'-'*(14-filled)}] {self.done}/27 fits "
            suffix=self.resources+' | '+duration(time.monotonic()-self.started)
            line=(prefix+self.task[:max(0,columns-len(prefix)-len(suffix))]+suffix)[:columns]
            self.stream.write('\r'+line+' '*max(0,min(self.width,columns)-len(line)))
            self.stream.flush()
            self.width=len(line)
