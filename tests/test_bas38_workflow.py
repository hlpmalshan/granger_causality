import tempfile
import unittest
from pathlib import Path
from src.stats.bas38_support import unit,job,name,point_key,direct_job
from src.stats.bas38_workflow import run
from src.stats.bas38_jobs import fit

CFG=dict(continuation_budget=400,midpoint_budget=300,retry_budget=300)


class Progress:
    done=0
    def phase(self,*args):self.done=0


class WorkflowTests(unittest.TestCase):
    def test_isolated_branches_one_midpoint_and_resume(self):
        owner=self
        class Executor:
            def __init__(self,root):self.root=root;self.items=[];self.new=0
            def run(self,key,spec):
                item=spec['item'];self.items.append(item)
                saved=unit(self.root,'test',key)
                if saved:return saved,{}
                self.new+=1
                if item['kind']!='DIRECT':
                    seed=unit(self.root,'test',item['seed_key'])
                    owner.assertTrue(seed['summary']['stationary'])
                    owner.assertEqual(seed['summary']['branch'],item['branch'])
                    owner.assertEqual(seed['summary']['alpha'],item['from_alpha'])
                failed=(item['kind']=='DIRECT' or (item['kind']=='CONTINUE' and (item['branch'],item['alpha']) in [('HIGH',.25),('LOW',.5)])
                    or (item['kind']=='MIDPOINT' and item['branch']=='LOW'))
                row=dict(item,stationary=not failed,status='BUDGET_EXHAUSTED_NOT_STATIONARY' if failed else 'REFERENCE_STATIONARY',
                    charged_evaluations=item['budget'] if failed else 6,observed_loglik=-100.)
                value=dict(item=item,state=None,param={},summary=row)
                unit(self.root,'test',key,lambda:value);return value,{}
        with tempfile.TemporaryDirectory() as tmp:
            for branch in ('HIGH','LOW'):
                unit(tmp,'test',point_key(branch,0.),lambda branch=branch:dict(param={},summary=dict(branch=branch,alpha=0.,stationary=True)))
            executor=Executor(tmp);self.assertEqual(run(tmp,CFG,'test',executor,Progress()),'COMPLETED')
            self.assertEqual(executor.items[0],direct_job())
            mids=[i for i in executor.items if i['kind']=='MIDPOINT']
            self.assertEqual([i['alpha'] for i in mids],[.125,.375]);self.assertTrue(all(i['budget']==300 for i in mids))
            retries=[i for i in executor.items if i['kind']=='RETRY']
            self.assertEqual(len(retries),1);self.assertEqual(retries[0]['from_alpha'],.125);self.assertEqual(retries[0]['budget'],300)
            self.assertTrue(any(i['branch']=='HIGH' and i['alpha']==1 for i in executor.items))
            self.assertFalse(any(i['branch']=='LOW' and i['alpha']>.5 for i in executor.items))
            self.assertIsNone(unit(tmp,'test',point_key('LOW',.5)))
            previous=executor.new;run(tmp,CFG,'test',executor,Progress());self.assertEqual(executor.new,previous)

    def test_cross_branch_seed_refused_before_model_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed=point_key('LOW',0.)
            unit(tmp,'test',seed,lambda:dict(param={},summary=dict(branch='LOW',alpha=0.,stationary=True)))
            with self.assertRaisesRegex(ValueError,'Cross-branch'):
                fit(tmp,'test',{},job('CONTINUE','HIGH',.25,seed,0.,400))


if __name__=='__main__':unittest.main()
