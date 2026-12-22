from src.utils.dntk38_environment import configure
configure()
import copy
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock
import numpy as np
from src.varx.dntk38_lasso import lasso_fista
from src.varx.dntk38_solvers import solve,LASSO,GLASSO,proximal
from src.stats.dntk38_support import OPTIONS
from src.stats.dntk38_resume import compatible,AUTHORIZATION,SNAPSHOT,_legacy
from src.utils.dntk38_io import unit,path_cache
from src.utils.qshrink38_io import atomic_json
from src.stats.gp_moment_meg_support import file_hash


class ResumeTests(unittest.TestCase):
    def test_small_coefficient_change_alone_cannot_stop_Lasso(self):
        G=np.array([[1.,.99],[.99,1.]]); h=np.array([1.,.3]); step=1/np.linalg.eigvalsh(G)[-1]
        _,_,success,certificate,delta,rejected=lasso_fista(G,h,.1,np.zeros(2),step,1,10.,1e-7)
        self.assertLess(delta,10.); self.assertFalse(success); self.assertGreater(certificate,1e-7); self.assertEqual(rejected,1)
        theta,iterations,success,certificate,_,rejected=lasso_fista(G,h,.1,np.zeros(2),step,500000,10.,1e-7)
        self.assertTrue(success); self.assertGreater(iterations,1); self.assertGreater(rejected,0)
        self.assertLessEqual(certificate,1e-7)
        check=proximal(theta-step*(G@theta-h),[np.array([0]),np.array([1])],step*.1)
        self.assertLessEqual(np.max(abs((theta-check)/step)),1e-7)

    def test_cap_increased_and_KKT_requirement_unchanged(self):
        G=np.array([[1.,.8],[.8,1.]]); h=np.array([.5,.2])
        result=solve(G,h,[np.array([0,1])],LASSO,.1,OPTIONS,np.zeros(2))
        self.assertEqual(result['row']['iteration_cap'],500000)
        self.assertEqual(result['row']['KKT_tolerance'],1e-7)
        self.assertLess(result['row']['coefficient_change'],1e-10)
        self.assertLessEqual(result['row']['KKT_residual'],1e-7)
        self.assertTrue(result['row']['warm_start_used'])

    def test_compatibility_rejects_scientific_or_tolerance_changes(self):
        old=dict(scientific='unchanged',implementation_hashes={'src/varx/dntk38_profile.py':'same'},
            solver_options=dict(proximal_max_iterations=100000,proximal_KKT_relative_tolerance=1e-7))
        new=copy.deepcopy(old); new['solver_options']['lasso_max_iterations']=500000
        compatible(old,new)
        with self.assertRaises(ValueError):
            compatible(old,dict(new,scientific='changed'))
        bad=copy.deepcopy(new); bad['solver_options']['proximal_KKT_relative_tolerance']=2e-7
        with self.assertRaises(ValueError):
            compatible(old,bad)
        bad=copy.deepcopy(new); bad['implementation_hashes']['src/varx/dntk38_profile.py']='changed'
        with self.assertRaises(ValueError):
            compatible(old,bad)

    def test_completed_bytes_and_old_path_points_survive_new_revision(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); (root/'logs').mkdir()
            unit(root,'old','FIT_done',lambda:dict(completed=True,A=np.array([1.,2.])))
            atomic_json(dict(wall_seconds=3.),root/'logs'/'FIT_done_cost.json')
            identity=dict(G='same',method='Lasso'); old_cache=path_cache(root,'old','target',identity)
            old_cache(.5,lambda:dict(theta=np.array([.25]),row=dict(KKT_residual=1e-8)))
            pointer=root/'checkpoints'/'target'/'path.pkl.model.json'; record=json.loads(pointer.read_text())
            sha=file_hash(root/'artifacts'/'FIT_done.pkl'); pointer_sha=file_hash(pointer)
            snapshot=dict(legacy_digest='old',artifacts={'FIT_done':sha},checkpoints={'target':dict(pointer_SHA256=pointer_sha,
                state_file=record['state_file'],state_SHA256=record['state_SHA256'])})
            atomic_json(snapshot,root/SNAPSHOT)
            atomic_json(dict(new_digest='new',legacy_digest='old',snapshot_SHA256=file_hash(root/SNAPSHOT)),root/AUTHORIZATION)
            _legacy.cache_clear()
            actual=unit(root,'new','FIT_done',lambda:self.fail('Completed estimate was recomputed'))
            np.testing.assert_array_equal(actual['A'],[1.,2.])
            cache=path_cache(root,'new','target',identity)
            point=cache(.5,lambda:self.fail('Accepted path point was recomputed'))
            np.testing.assert_array_equal(point['theta'],[.25])
            cache(.25,lambda:dict(theta=np.array([.5]),row=dict(KKT_residual=1e-8)))
            again=path_cache(root,'new','target',identity)
            again(.5,lambda:self.fail('Old point duplicated')); again(.25,lambda:self.fail('New point duplicated'))
            self.assertEqual(file_hash(pointer),pointer_sha)
            self.assertEqual(file_hash(root/'artifacts'/'FIT_done.pkl'),sha)
            from src.stats.dntk38_execution import Executor
            executor=object.__new__(Executor); executor.root=root; executor.digest='new'
            executor._process=Mock(side_effect=AssertionError('Completed worker launched'))
            executor.run('FIT_done',{}); executor._process.assert_not_called()


if __name__=='__main__':
    unittest.main()
