from src.utils.ridge38_environment import configure,native
configure()
import copy
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from src.ssm.ridge38_curvature import coordinates,directions,perturb,valid,probe
from test_ridge38_metrics import defaults


class CurvatureTests(unittest.TestCase):
    def state(self,q=1.):
        p=dict(A=np.zeros((1,2,2)),Theta=np.zeros((2,1,4)),Q=np.eye(2)*q)
        recent=[]
        for i in range(11):
            v=copy.deepcopy(p);v['Theta'][0,0,0]=i*1e-4;recent.append((140+i,v))
        return SimpleNamespace(param=recent[-1][1],observed_loglik=0.,recent_params=recent)

    def test_free_coordinate_probes_preserve_fixed_edge_basis_and_Q_structure(self):
        s=self.state();d=directions(s,0,1)
        np.testing.assert_array_equal(d['control'],directions(s,0,1)['control'])
        self.assertAlmostEqual(np.linalg.norm(d['drift']),1.)
        self.assertAlmostEqual(np.linalg.norm(d['control']),1.)
        for kind in ('drift','control'):
            p=perturb(s.param,d[kind],1e-3,0,1)
            np.testing.assert_array_equal(p['A'][:,0,1],s.param['A'][:,0,1])
            self.assertTrue(valid(p,s.param,0,1)[0])
            np.testing.assert_allclose(coordinates(p,0,1)-coordinates(s.param,0,1),1e-3*d[kind],rtol=1e-10,atol=1e-13)

    def test_quadratic_curvature_and_common_epsilon_backtracking(self):
        s=self.state(q=1e-5);center=coordinates(s.param,0,1)
        data=dict(y=np.zeros((10,2)),u=np.zeros((10,1)),input_prehistory=np.zeros((20,1)))
        item=dict(target=0,source=1)
        def likelihood(data,param,*args):
            self.assertTrue(valid(param,s.param,0,1)[0])
            return -.5*np.linalg.norm(coordinates(param,0,1)-center)**2
        with tempfile.TemporaryDirectory() as tmp:
            with patch('src.ssm.ridge38_curvature.innovations',side_effect=likelihood):
                r=probe(data,s,item,defaults(),native(tmp),'test')
        self.assertEqual(len(r['rows']),3)
        for row in r['rows']:
            self.assertTrue(row['valid']);self.assertGreater(row['halvings'],0)
            self.assertAlmostEqual(row['drift_curvature'],1.,places=7)
            self.assertAlmostEqual(row['control_curvature'],1.,places=7)
        self.assertFalse(r['ridge_curvature_supported'])


if __name__=='__main__':unittest.main()
