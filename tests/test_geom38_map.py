import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import copy
import tempfile
import unittest
import numpy as np
from test_ncyw38_case import fixture
from src.ssm.geom38_map import Layout,sweep,conditional_propose
from src.ssm.geom38_tangent import Tangent
from src.ssm.plik38_profile import optimize,packed
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.stats.gp_moment_meg_support import filesystem_path


def example():
    data,*_=fixture();param=dict(A=data['A']*.8,Theta=data['Theta_true']*.8,Q=data['Q']*1.1)
    return data,param,Layout(param,0,1)


class MapTests(unittest.TestCase):
    def test_layout_and_original_map(self):
        data,param,layout=example();x=layout.pack(param)
        for key in param:np.testing.assert_array_equal(layout.unpack(x,param)[key],param[key])
        actual,meta=sweep(data,param,layout)
        with tempfile.TemporaryDirectory() as tmp:
            path=filesystem_path(tmp)/'model.pkl'
            optimize(data,param,0,1,param['A'][:,0,1],3,dict(profile_max_iterations=1),path,'test',{})
            expected=load_model(path,'test')
        for key in param:np.testing.assert_array_equal(actual[key],expected.param[key])
        self.assertEqual(meta['observed_loglik'],expected.observed_loglik)
        self.assertEqual(layout.record()['free_A'],param['A'].size-len(param['A']))

    def test_analytic_tangent_against_independent_map_finite_differences(self):
        data,param,layout=example();cache=Tangent(data,param,layout);rng=np.random.default_rng(38016);x=layout.pack(param)
        vectors=[rng.normal(size=len(x)) for _ in range(10)]
        vectors += [mask.astype(float) for mask in layout.groups.values()]
        for v in vectors:
            v/=np.linalg.norm(v);jv=cache.jvp(v)
            errors=[]
            for eps in (1e-3,3e-4,1e-4,3e-5):
                plus,a=sweep(data,layout.unpack(x+eps*v,param),layout)
                minus,b=sweep(data,layout.unpack(x-eps*v,param),layout)
                self.assertTrue(a['smooth_branch'] and b['smooth_branch'])
                fd=(layout.pack(plus)-layout.pack(minus))/(2*eps)
                errors.append(np.linalg.norm(fd-jv)/max(np.linalg.norm(jv),1e-14))
            self.assertLess(max(errors[-2:]),1e-4,errors)
        a,b=vectors[:2]
        np.testing.assert_allclose(cache.jvp(a+b),cache.jvp(a)+cache.jvp(b),rtol=1e-10,atol=1e-11)

    def test_restricted_map_freezes_complement_and_has_correct_tangent(self):
        data,param,layout=example();cache=Tangent(data,param,layout);x=layout.pack(param)
        rng=np.random.default_rng(38017)
        for level in range(1,6):
            mask=layout.subset(level);v=rng.normal(size=len(x))*mask;v/=np.linalg.norm(v)
            out=conditional_propose(cache.stats,param,layout,level)
            np.testing.assert_array_equal(layout.pack(out)[~mask],x[~mask])
            eps=1e-4
            plus,_=sweep(data,layout.unpack(x+eps*v,param),layout,level)
            minus,_=sweep(data,layout.unpack(x-eps*v,param),layout,level)
            fd=(layout.pack(plus)-layout.pack(minus))/(2*eps)
            np.testing.assert_allclose(cache.jvp(v,level),fd,rtol=1e-4,atol=1e-7)


if __name__=='__main__':unittest.main()
