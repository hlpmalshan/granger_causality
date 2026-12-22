"""All development posterior regimes and matched frozen M-steps; no confirmation."""
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import gc
from src.stats.dntk38_support import *
from src.stats.dntk38_case import REGCODE


class Study:
    def __init__(self,root,cfg,digest,executor,progress,report=None):
        self.root,self.cfg,self.digest,self.executor,self.progress,self.report=root,cfg,digest,executor,progress,report

    def prepare(self):
        for c in cases():
            prepare_case(self.root,self.digest,*c)

    def batch(self,jobs,label):
        self.progress.phase(label,len(jobs)); done=0
        def run_committed(name,spec):
            # Executor commits the resumable artifact before returning. Keep
            # only completion in the Future, never the large result payload.
            value,cost=self.executor.run(name,spec)
            if not value['completed']:
                raise ValueError('Partial frozen-posterior unit cannot count as completed')
        iterator=iter(jobs)
        with ThreadPoolExecutor(max_workers=self.executor.workers) as pool:
            futures=set()
            def submit_next():
                job=next(iterator,None)
                if job is not None:
                    futures.add(pool.submit(run_committed,*job))
            for _ in range(self.executor.workers):
                submit_next()
            try:
                while futures:
                    completed,_=wait(futures,return_when=FIRST_COMPLETED)
                    for future in completed:
                        future.result()
                        futures.remove(future)
                        done+=1; self.progress.done=done
                    if self.report:
                        self.report()
                    # At one worker the next fit cannot overlap the temporary
                    # summary tables. Release reporting cycles before launch.
                    gc.collect()
                    for _ in completed:
                        submit_next()
            except BaseException as error:
                self.executor.request_stop(str(error),getattr(error,'category','WORKER_FAILURE'))
                for future in futures:
                    future.cancel()
                raise

    def run(self):
        self.prepare()
        # Complete the entire moment-replay gate before any production Dantzig
        # comparison. A failure in any regime cannot be hidden by another one.
        post=[]; fits=[]
        for regime in REGIMES:
            for c in cases():
                k=key(*c); suffix=k+'_'+REGCODE[regime]; meta=metadata(*c,'FROZEN_POSTERIOR_COMPARISON',regime)
                post.append(('POST_'+suffix,dict(kind='POSTERIOR',case_key=k,posterior_regime=regime,meta=meta)))
                fits.append(('FIT_'+suffix,dict(kind='FIT',case_key=k,posterior_regime=regime,meta=meta)))
        self.batch(post,'POSTERIOR REPLAY')
        atomic_json(dict(passed=True,completed_posteriors=54,confirmation_used=False,all_M_steps_share_frozen_moments=True,
            configuration_digest=self.digest),self.root/'posterior_replay_gate.json')
        self.batch(fits,'FROZEN M-STEPS')
        return 'COMPLETED'
