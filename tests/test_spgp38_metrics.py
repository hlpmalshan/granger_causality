from src.utils.spgp38_environment import configure
configure()
import unittest
from unittest.mock import patch
import numpy as np
from src.stats.spgp38_lgc import evaluate as lgc
from src.stats.spgp38_metrics import spectral_energy
from src.stats.lasso_gc_statistic import fit_standardized_lasso
from src.ssm.trfb38_basis import trf_features,gaussian_basis
from src.gc.spectral_varx_gc import integrate_spectral_score
from src.stats.gp_ard_diagnostics import production_spectra


class MetricTests(unittest.TestCase):
    def test_lgc_target_resume_skips_completed_solver_work(self):
        rng=np.random.default_rng(3807); x=rng.normal(size=(60,3))
        data=dict(u=rng.normal(size=(60,1)),input_prehistory=np.zeros((20,1)),mask=np.array([[False,True,False],[False,False,True],[True,False,False]]))
        blocks={}
        def cached(target,calculate):
            if target not in blocks:
                blocks[target]=calculate()
            return blocks[target]
        first=lgc(x,data,dict(lgc_lambda_fraction=.003),target_cache=cached)
        with patch('src.stats.spgp38_lgc.fit_standardized_lasso',side_effect=AssertionError('completed LGC target was refitted')):
            resumed=lgc(x,data,dict(lgc_lambda_fraction=.003),target_cache=cached)
        np.testing.assert_array_equal(first['scores'],resumed['scores'])
        self.assertEqual(first['row'],resumed['row'])

    def test_lgc_keeps_identical_trf_and_canonical_loss(self):
        rng=np.random.default_rng(3806); x=rng.normal(size=(100,3)); u=rng.normal(size=(100,1)); pre=rng.normal(size=(20,1))
        data=dict(u=u,input_prehistory=pre,mask=~np.eye(3,dtype=bool))
        data['mask'][0,2]=False
        records=[]
        def fit(X,y,penalty):
            result=fit_standardized_lasso(X,y,penalty); records.append((X.copy(),result)); return result
        with patch('src.stats.spgp38_lgc.fit_standardized_lasso',side_effect=fit):
            value=lgc(x,data,dict(lgc_lambda_fraction=.003))
        phi=trf_features(np.vstack((pre,u)),gaussian_basis())[-len(u):][5:]
        for design,result in records:
            np.testing.assert_array_equal(design[:,-4:],phi)
            self.assertIn(design.shape[1],(19,14))
        full,reduced=records[0][1],records[1][1]
        self.assertAlmostEqual(value['edges'][0]['LGC_raw'],reduced['loss']/max(full['loss'],1e-15)-1)
        self.assertEqual(len(value['edges']),6)

    def test_unmasked_transfer_energy_includes_indirect_paths(self):
        A=np.zeros((5,3,3)); A[0]=np.array([[.3,0,0],[.4,.3,0],[0,.4,.3]])
        Q=np.eye(3); mask=np.array([[False,False,False],[True,False,False],[False,True,False]])
        retained=mask|np.eye(3,dtype=bool); data=dict(A=A,Q=Q,mask=mask)
        row,edges,energy=spectral_energy(A,Q,data,dict(n_frequencies=128),retained)
        self.assertEqual(A[:,2,0].sum(),0.)
        self.assertGreater(energy[2,0],0.)
        edge=next(r for r in edges if r['target']==2 and r['source']==0)
        self.assertFalse(edge['selected_by_screen'])
        omega=np.linspace(0,np.pi,128); expected=integrate_spectral_score(omega,production_spectra(A,Q,omega)[:,2,0])['integral']
        self.assertEqual(energy[2,0],expected)
        self.assertGreater(row['FP_GC_ENERGY_EXCLUDED_TOTAL'],0.)
        self.assertAlmostEqual(row['FP_GC_MASS_FRACTION'],row['FP_GC_ENERGY_TOTAL']/(row['FP_GC_ENERGY_TOTAL']+row['ACTIVE_GC_ENERGY_TOTAL']))


if __name__=='__main__':
    unittest.main()
