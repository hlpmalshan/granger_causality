from src.utils.pm40_environment import configure
configure()
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.ssm.pm40_group import groups,standardized,objective,proximal_row,candidate
from src.ssm.em_varx_p_known_c_group_lasso_posterior_moments import solve_standardized_covariance_group_lasso
from src.ssm.pm40_moments import observed_inputs,from_smoother,recurrent_statistics,smooth
from src.stats.pm40_support import numerical
from src.ssm.bq38_moments import posterior_moments
from src.ssm.em_varx_p_known_c_l1_mstep_posterior_moments import build_posterior_moment_statistics


class GroupTests(unittest.TestCase):
    def test_zero_proximal_matches_historical_solver_and_group_indexing(self):
        rng=np.random.default_rng(400101);X=rng.normal(size=(80,15));G=X.T@X/80;h=rng.normal(size=15)
        old=rng.normal(size=15);ridge=np.full(15,1e-4);group=groups(5,3,1);cfg=numerical()
        self.assertEqual([g.tolist() for g in group],[[0,3,6,9,12],[2,5,8,11,14]])
        expected=solve_standardized_covariance_group_lasso(G,h,group,.003,ridge,old,5000,1e-7)
        actual,meta=proximal_row(G,h,group,ridge,old,0.,80,.4,cfg)
        np.testing.assert_array_equal(actual,expected['beta']);self.assertEqual(meta['lambda_effective'],expected['lambda_effective'])

    def test_transformed_proximal_gradient_and_row_full_objectives(self):
        rng=np.random.default_rng(400102);m,p=3,5;X=rng.normal(size=(80,m*p));G=X.T@X/80;H=rng.normal(size=(m,m*p))
        A=rng.normal(size=(m,m*p));old=rng.normal(size=A.shape);q=np.array([.2,.5,.8]);gamma=np.array([2.,3.,4.]);ridge=np.full(m*p,1e-4)
        row_sum=sum(objective(A[i],G,H[i],groups(p,m,i),ridge,.003,old[i],gamma[i],80,q[i]) for i in range(m))
        scale=np.sqrt(np.diag(G));U=A*scale;gram=G/np.outer(scale,scale);cross=H/scale
        full=0.
        for i in range(m):
            group=groups(p,m,i);lam=.003*max(np.linalg.norm(cross[i,g]) for g in group)
            full+=80/q[i]*(.5*U[i]@gram@U[i]-cross[i]@U[i]+.5*np.sum(ridge*U[i]**2)+lam*sum(np.linalg.norm(U[i,g]) for g in group))
        full+=.5*np.sum(gamma[:,None]*(A-old)**2)
        self.assertAlmostEqual(row_sum,full,places=9)
        i=1;group=groups(p,m,i);lam=.003*max(np.linalg.norm(cross[i,g]) for g in group)
        grad=gram@U[i]-cross[i]+ridge*U[i]
        for g in group:grad[g]+=lam*U[i,g]/np.linalg.norm(U[i,g])
        physical=80/q[i]*scale*grad+gamma[i]*(A[i]-old[i])
        direction=rng.normal(size=m*p);epsilon=1e-6
        plus=objective(A[i]+epsilon*direction,G,H[i],group,ridge,.003,old[i],gamma[i],80,q[i])
        minus=objective(A[i]-epsilon*direction,G,H[i],group,ridge,.003,old[i],gamma[i],80,q[i])
        self.assertAlmostEqual((plus-minus)/(2*epsilon),physical@direction,places=5)

    def test_trust_doubling_and_baseline_slow_candidate_equality(self):
        m,p,N=3,5,50;cfg=numerical();param=dict(A=np.zeros((p,m,m)),Theta=np.zeros((m,1,4)),Q=.5*np.eye(m))
        moments=dict(S_XX=N*np.eye(p*m),S_Xx=10*N*np.ones((p*m,m)),S_XU=np.zeros((p*m,4)),S_xx=np.eye(m),
            S_Ux=np.zeros((4,m)),S_UU=np.eye(4),U=np.zeros((N+1,4)),N_eff=N)
        a,_=candidate(param,moments,None,'A',cfg);b,_=candidate(param,moments,None,'B',cfg)
        np.testing.assert_array_equal(a,b)
        d,trace=candidate(param,moments,1,'D',cfg)
        self.assertGreater(trace[0]['trust_doublings'],0);self.assertLessEqual(trace[0]['normalized_row_movement'],.05)
        np.testing.assert_array_equal(d[:,[0,2]],param['A'][:,[0,2]])

    def test_old_and_production_moment_windows_agree_on_shared_transitions(self):
        from test_geom38_map import example
        from src.ssm.plik38_likelihood import features
        from src.ssm.trfb38_basis import trf_drive
        from src.ssm.restart38_kalman import drive_smoother
        data,param,_=example();phi=features(data);p,m,_=param['A'].shape
        raw=drive_smoother(data['y'],trf_drive(param['Theta'],phi),param['A'],data['C'],param['Q'],data['R'],full=True)
        old=build_posterior_moment_statistics(raw,phi,p,1,m)
        trimmed=dict(smoother={k:v[p-1:] for k,v in raw['smoother'].items() if isinstance(v,np.ndarray)})
        new=posterior_moments(trimmed,phi[p-1:],1,m);N=new['N_eff'];d=p*m
        np.testing.assert_allclose(new['S_XX']/N,old['G'][:d,:d],rtol=1e-13,atol=1e-13)
        np.testing.assert_allclose(new['S_Xx']/N,old['H'][:d],rtol=1e-13,atol=1e-13)
        observed=observed_inputs(data);self.assertEqual(set(observed),{'y','u','C','R','input_prehistory'})
        first=smooth(observed,param);changed={**data,'A':data['A']*1e5,'x':data['x']*1e5,'mask':~data['mask']}
        second=smooth(observed_inputs(changed),param)
        np.testing.assert_array_equal(first['moments']['S_XX'],second['moments']['S_XX'])

    def test_partial_reporting_and_conservative_success_gate(self):
        from src.stats.pm40_metrics import comparisons
        from src.stats.pm40_reporting import save
        cfg=dict(latent_NMSE_tolerance=.05)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'logs').mkdir()
            result=save(root,cfg,'test','READY_TO_RUN')
            self.assertEqual(result['primary_diagnosis'],'UNASSESSED')
            self.assertEqual(len(list((root/'plots').glob('*.png'))),6)
            self.assertTrue((root/'run_level_metrics.csv').exists())
        values=[];pairs=[]
        for stage in ('I','II'):
            for arm in ('A','D'):
                for start in range(3):
                    values.append(dict(row=dict(stage=stage,arm=arm,start=start,converged=True,spectral_radius=.9,
                        RelErr_A=1. if arm=='A' else .8,A_AUPRC=.4 if arm=='A' else .5,GC_AUPRC=.3 if arm=='A' else .4,
                        GC_NRMSE=1.,state_NMSE=1.,observed_loglik=-100.,B_relative_error=0.,Q_relative_error=0.)))
                    pairs.append(dict(stage=stage,arm=arm,D_A=.2 if arm=='A' else .1))
        self.assertEqual(comparisons(values,pairs,cfg,True)[1]['primary_diagnosis'],'METHOD_PROMISING')
        values[-1]['row']['converged']=False
        self.assertEqual(comparisons(values,pairs,cfg,True)[1]['primary_diagnosis'],'UNASSESSED')


if __name__=='__main__':unittest.main()
