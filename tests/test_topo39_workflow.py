import tempfile
import unittest
from pathlib import Path
from src.stats.topo39_support import unit
from src.stats.topo39_workflow import Runner

CFG=dict(minimum_global_step=.03125,inserted_budget=400,retry_budget=400,local_budget=350,local_helper_budget=350,local_retry_budget=350,local_helper_step=.01)


class Progress:
    done=0
    def phase(self,*args):self.done=0


class FakeExecutor:
    def __init__(self,root,fail):self.root=root;self.fail=fail;self.items=[];self.new=0
    def run(self,key,spec):
        item=spec['item'];self.items.append(item);saved=unit(self.root,'test',key)
        if saved:return saved,{}
        self.new+=1;seed=unit(self.root,'test',item['seed_key']);older=unit(self.root,'test',item['older_key']) if item['older_key'] else None
        assert seed['summary']['branch']==item['branch']
        if older:assert older['summary']['branch']==item['branch']
        failed=self.fail(item,seed)
        value=dict(item=item,param={},state=None,summary=dict(item,stationary=not failed,
            status='BUDGET_EXHAUSTED_NOT_STATIONARY' if failed else 'REFERENCE_STATIONARY',charged_evaluations=item['budget'] if failed else 6))
        unit(self.root,'test',key,lambda:value);return value,{}


def references(root):
    for key,alpha in [('H0',0.),('H025',.25),('H1',1.),('D1',1.)]:
        unit(root,'test','REF_'+key,lambda alpha=alpha:dict(item=dict(alpha=alpha),param={},state=None,summary=dict(alpha=alpha,stationary=True)))


class WorkflowTests(unittest.TestCase):
    def test_recursive_halving_minimum_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            references(tmp);executor=FakeExecutor(tmp,lambda i,s:abs(i['alpha']-s['summary']['alpha'])>.03125+1e-12)
            r=Runner(tmp,CFG,'test',executor,Progress());r.global_path('HIGH_FORWARD',('H0',),(.125,),500)
            self.assertTrue(r.statuses['HIGH_FORWARD']['complete'])
            self.assertEqual(sorted(set(a['step_size'] for a in r.attempts)),[.03125,.0625,.125])
            self.assertTrue(all(i['budget']==400 for i in executor.items if i['role']!='REQUESTED'))
            old=executor.new;r=Runner(tmp,CFG,'test',executor,Progress());r.global_path('HIGH_FORWARD',('H0',),(.125,),500)
            self.assertEqual(executor.new,old)

    def test_failed_forward_does_not_seed_backward_or_direct(self):
        with tempfile.TemporaryDirectory() as tmp:
            references(tmp);executor=FakeExecutor(tmp,lambda i,s:i['branch']=='HIGH_FORWARD')
            r=Runner(tmp,CFG,'test',executor,Progress());r.global_path('HIGH_FORWARD',('H0',),(.125,),500)
            self.assertFalse(r.statuses['HIGH_FORWARD']['complete']);self.assertEqual(r.statuses['HIGH_FORWARD']['minimum_step_attempted'],.03125)
            r.global_path('HIGH_BACKWARD',('H1',),(.875,),500);r.global_path('DIRECT_S0_BRANCH',('D1',),(.875,),400)
            self.assertTrue(r.statuses['HIGH_BACKWARD']['complete']);self.assertTrue(r.statuses['DIRECT_S0_BRANCH']['complete'])

    def test_one_local_helper_and_independent_return_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            references(tmp);executor=FakeExecutor(tmp,lambda i,s:i['phase']=='OUT' and i['alpha']==.96 and i['role']=='REQUESTED')
            r=Runner(tmp,CFG,'test',executor,Progress());r.local_path('LOCAL_TRUTH_LOWER',(.98,.96,.92))
            self.assertTrue(r.statuses['LOCAL_TRUTH_LOWER']['complete'])
            helpers=[a for a in r.attempts if a['role']=='LOCAL_HELPER'];self.assertEqual(len(helpers),1)
            self.assertAlmostEqual(helpers[0]['step_size'],.01);self.assertEqual(helpers[0]['budget'],350)
            self.assertEqual(sum(i['alpha']==.96 and i['phase']=='RETURN' for i in executor.items),1)
            self.assertTrue(all(i['branch']=='LOCAL_TRUTH_LOWER' for i in executor.items))


if __name__=='__main__':unittest.main()
