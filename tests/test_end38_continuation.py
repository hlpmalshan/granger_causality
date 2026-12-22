import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.ssm.end38_continuation import continue_endpoint,CheckpointValidationFailure,anderson_candidate
from src.stats.end38_reporting import charged_trace


def example():
    ll=lambda x:-float(np.sum((x-1)**2))
    def ordinary(x):
        y=.9*x+.1;return y,dict(observed_loglik=ll(y))
    def evaluate(x):return True,dict(observed_loglik=ll(x))
    def assess(x,y,a,b):
        residual=float(np.linalg.norm(y-x)/(1+np.linalg.norm(x)))
        return dict(fixed_point_residual=residual,passed=residual<1e-5 and abs(b-a)/(1+abs(a))<1e-8)
    return ll,ordinary,evaluate,assess


class ContinuationTests(unittest.TestCase):
    def test_trigger_followed_by_five_dedicated_ordinary_sweeps_and_exact_resume(self):
        ll,ordinary,evaluate,assess=example()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);args=(np.ones(3),0.,ordinary,evaluate,assess)
            actual=continue_endpoint(*args,root/'full.pkl','test',{},100,False)
            self.assertTrue(actual.stationary);self.assertEqual(actual.used,6);self.assertEqual(actual.proposals,0)
            self.assertTrue(actual.history_[0]['verification_trigger'])
            self.assertFalse(actual.history_[0]['is_verification_sweep'])
            self.assertTrue(all(r['is_verification_sweep'] for r in actual.history_[1:]))
            def pause(message):raise RuntimeError('pause after atomic commit')
            with self.assertRaisesRegex(RuntimeError,'pause'):
                continue_endpoint(*args,root/'resume.pkl','test',{},100,False,progress=pause)
            resumed=continue_endpoint(*args,root/'resume.pkl','test',{},100,False)
            self.assertEqual(resumed.history_,actual.history_);np.testing.assert_array_equal(resumed.x,actual.x)
            def no_work(*args):raise AssertionError('Repeated completed endpoint')
            reused=continue_endpoint(args[0],args[1],no_work,no_work,no_work,root/'resume.pkl','test',{},100,False)
            self.assertEqual(reused.used,6)
            with self.assertRaises(CheckpointValidationFailure):continue_endpoint(*args,root/'resume.pkl','changed',{},100,False)

    def test_failed_verification_resets_and_requires_five_new_sweeps(self):
        ll,ordinary,evaluate,base=example();calls=0
        def assess(*args):
            nonlocal calls
            calls+=1;return dict(fixed_point_residual=0.,passed=calls!=3)
        with tempfile.TemporaryDirectory() as tmp:
            state=continue_endpoint(np.ones(2),0.,ordinary,evaluate,assess,Path(tmp)/'state.pkl','test',{},20,False)
            self.assertEqual(state.used,9);self.assertEqual(state.history_[2]['verification_streak'],0)
            self.assertEqual(state.history_[2]['mode_after'],'CONTINUATION');self.assertEqual(state.verification_streak,5)

    def test_caps_charge_rejected_proposals_and_memory_retry_only_on_lstsq_failure(self):
        ll,ordinary,evaluate,assess=example()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            ordinary_only=continue_endpoint(np.zeros(3),ll(np.zeros(3)),ordinary,evaluate,assess,root/'ordinary.pkl','test',{},3,False)
            self.assertEqual(ordinary_only.status,'BUDGET_EXHAUSTED_NOT_STATIONARY');self.assertEqual(ordinary_only.used,3);self.assertEqual(ordinary_only.proposals,0)
            def reject(x):return False,dict(reason='REJECTED_TEST')
            rejected=continue_endpoint(np.zeros(3),ll(np.zeros(3)),ordinary,reject,assess,root/'reject.pkl','test',{},10,True)
            self.assertEqual(rejected.used,10);self.assertEqual(rejected.used,rejected.map_evaluations+rejected.anderson_evaluations)
            self.assertGreater(rejected.rejected,0);self.assertEqual(rejected.anderson_evaluations,0)
            with patch('src.ssm.end38_continuation.np.linalg.lstsq',side_effect=np.linalg.LinAlgError('controlled numerical failure')):
                failed=continue_endpoint(np.zeros(3),ll(np.zeros(3)),ordinary,evaluate,assess,root/'lstsq.pkl','test',{},10,True)
            self.assertEqual(failed.memory,5);self.assertTrue(failed.memory_retry);self.assertEqual(failed.used,10)
            successful=continue_endpoint(np.zeros(3),ll(np.zeros(3)),ordinary,evaluate,assess,root/'anderson.pkl','test',{},40,True)
            self.assertTrue(successful.stationary);self.assertGreater(successful.accepted,0)
            self.assertTrue(all(not r['accelerated_proposal'] for r in successful.history_[-5:]))
            def reject_evaluated(x):return False,dict(reason='MODEL_EVALUATED_REJECTION',model_evaluated=True,observed_loglik=-1e9)
            counted=continue_endpoint(np.zeros(3),ll(np.zeros(3)),ordinary,reject_evaluated,assess,root/'counted.pkl','test',{},10,True)
            self.assertGreater(counted.anderson_evaluations,0)
            events=charged_trace([dict(alpha=0.,**r) for r in counted.history_])
            self.assertEqual([r['evaluation_counter'] for r in events],list(range(1,counted.used+1)))
            self.assertEqual(sum(r['accelerated_proposed'] for r in events),counted.proposals)

    def test_anderson_generation_and_rank_deficiency_detection(self):
        x=np.zeros(3);y=.9*x+.1;z=.9*y+.1;r0=y-x;r1=z-y
        np.testing.assert_allclose(anderson_candidate([x,y],[r0,r1],z,r1),np.ones(3),atol=1e-14)
        with self.assertRaises(np.linalg.LinAlgError):
            anderson_candidate([x,y,z],[r0,r1,.9*r1],.9*z+.1,.9*r1)

    def test_numerical_failure_is_distinct_and_charged(self):
        def fail(x):raise FloatingPointError('controlled invalid map')
        with tempfile.TemporaryDirectory() as tmp:
            state=continue_endpoint(np.zeros(2),0.,fail,None,None,Path(tmp)/'state.pkl','test',{},100,False)
            self.assertEqual(state.status,'NUMERICAL_FAILURE');self.assertFalse(state.stationary)
            self.assertEqual(state.used,1);self.assertEqual(state.map_evaluations,1)


if __name__=='__main__':unittest.main()
