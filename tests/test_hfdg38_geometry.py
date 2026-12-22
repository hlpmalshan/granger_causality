from src.utils.hfdg38_environment import configure
configure()
import unittest
import numpy as np
from src.stats.hfdg38_geometry import canonical_data,score_at,edge,signed_svd_inverse,assemble
from src.stats.edge_uq_validation import small_score_case
from src.ssm.trfb38_basis import gaussian_basis,reconstruct_B
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data
from src.stats.edge_orthogonal_uq import hac_meat


def fixture(T=60):
    old=small_score_case(T=T); rng=np.random.default_rng(380700)
    theta=rng.normal(0,.1,(3,2,4)); B=reconstruct_B(theta,gaussian_basis())
    u=rng.normal(size=(T+25,2))
    sim=generate_ssm_varx_p_data(old['A'],B,u,old['Q'],old['R'],C=old['C'],burn_in=25,random_seed=380701)
    data={**old,'B':B,'Theta_true':theta,'u':sim['u'],'input_prehistory':u[5:25],
          'x':sim['x'],'y':sim['y'],'mask':np.any(old['A']!=0,axis=0)&~np.eye(3,dtype=bool)}
    fit=dict(A=old['A'].copy(),Theta=theta,Q=old['Q'].copy(),B=B)
    return data,fit


class GeometryTests(unittest.TestCase):
    def test_block_canonical_bridge_and_primary_audit(self):
        data,fit=fixture(); before=fit['A'].copy()
        a=edge(data,fit,1,0,backend='canonical'); b=edge(data,fit,1,0,backend='block')
        np.testing.assert_allclose(a['score_mean'],b['score_mean'],atol=2e-8,rtol=1e-5)
        np.testing.assert_allclose(a['H'],b['H'],atol=2e-7,rtol=1e-4)
        self.assertTrue(b['row']['HFD_valid']); self.assertLess(b['row']['observed_gradient_relative_error'],1e-4)
        audit=edge(data,fit,1,0,epsilon=1e-4)
        self.assertLess(np.linalg.norm(b['H_sym']-audit['H_sym'])/max(1,np.linalg.norm(b['H_sym'])),1e-3)
        np.testing.assert_array_equal(before,fit['A'])
        self.assertTrue(b['row']['edge_zero_anchor_exact'])
        np.testing.assert_allclose(b['J'],hac_meat(b['time_scores'],10)/len(data['y']),atol=0,rtol=0)
        Hplus,_=signed_svd_inverse(b['H_sym'])
        np.testing.assert_allclose(b['V'],Hplus@b['J']@Hplus.T/len(data['y']),atol=1e-12)
        self.assertGreaterEqual(np.linalg.eigvalsh(b['V']).min(),-1e-12)

    def test_temporal_sequence_is_innovations_not_fisher_decomposition(self):
        data,fit=fixture(40); adapted=canonical_data(data,fit); A=adapted['A'].copy(); A[:,1,0]=0.
        primary=edge(data,fit,1,0)
        terms=[]
        for sign in (1,-1):
            changed=A.copy(); changed[0,1,0]+=sign*3e-5
            terms.append(score_at(adapted,changed,1,0,'canonical')['innovation_terms'])
        np.testing.assert_allclose(primary['time_scores'][:,0],(terms[0]-terms[1])/(6e-5),atol=2e-8,rtol=1e-5)
        np.testing.assert_array_equal(primary['time_scores'][0],np.zeros(5))

    def test_signed_svd_includes_exact_boundary_and_does_not_floor(self):
        matrix=np.diag([2.,-1.,2e-10,1e-12,0.])
        inverse,diagnostic=signed_svd_inverse(matrix)
        self.assertEqual(diagnostic['rank'],3)
        np.testing.assert_array_equal(inverse,np.diag([.5,-1.,5e9,0.,0.]))
        self.assertEqual(diagnostic['min_eigenvalue'],-1.)
        self.assertEqual(signed_svd_inverse(np.zeros((5,5)))[1]['rank'],0)

    def test_score_does_not_use_unknown_truth_parameters(self):
        data,fit=fixture(30); original=edge(data,fit,1,0)
        changed=dict(data,A=np.ones_like(data['A'])*100,B=np.zeros_like(data['B']),Q=99*np.eye(3),
            x=np.zeros_like(data['x']),mask=~data['mask'])
        other=edge(changed,fit,1,0)
        for name in ('H','J','V','score_mean','time_scores'):
            np.testing.assert_array_equal(original[name],other[name])

    def test_nonfinite_geometry_is_recorded_as_invalid_without_zero_imputation(self):
        columns=[dict(H_column=np.eye(5)[:,lag],innovation_score=np.ones(10),fallback_count=0) for lag in range(5)]
        columns[2]['innovation_score'][3]=np.nan
        value=assemble(dict(total_score=np.ones(5)*10),columns,0,1,3e-5,10)
        self.assertFalse(value['row']['HFD_valid'])
        self.assertEqual(value['row']['HFD_score_status'],'HFD_SCORE_INVALID')
        self.assertTrue(np.isnan(value['row']['HFD_SUPPORT_SCORE']))
        self.assertFalse(value['row']['HAC_finite'])
        columns[1]['H_column'][0]=np.nan
        value=assemble(dict(total_score=np.ones(5)*10),columns,0,1,3e-5,10)
        self.assertEqual(value['row']['HFD_numerical_failure'],'NONFINITE_MATRIX')


if __name__=='__main__':
    unittest.main()
