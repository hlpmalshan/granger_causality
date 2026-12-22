"""37G kernels, conjugate edge updates, frozen support, gating and restart."""
from src.utils.tempered_environment import configure
configure()
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from scipy.linalg import cho_factor
from scipy.special import digamma,gammaln
from scipy.stats import multivariate_normal,gamma
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data
from src.ssm.hybrid_gp_refit import select_support,array_hash
from src.ssm.high_recall_screens import retained_mask
from src.ssm.multiscore_refit import make_model as old_model
from src.ssm.multiscore_screens import score_values,score_ranks
from src.ssm.tempered_kernels import METHODS,IDENTITY,CURRENT,kernel_definitions,definition,normalize,provenance
from src.ssm.tempered_refit import make_model,TemperedGPRefit
from src.ssm.tempered_screen import frozen_screen_scores,make_support
from src.stats.tempered_support import configuration,STAGES,SCREEN_PATH,SCREEN_SHA256,screen_rule,load_development,unit,atomic_json,file_hash
from src.stats.tempered_diagnostics import summarize_edges,excess_decomposition,run_diagnostic
from src.stats.tempered_metrics import assess,select_survivors,select_winner,rank_triage,pareto_front,bootstrap,production_spectra
from src.stats.tempered_jobs import run_job,worker,check_frozen
from src.stats.tempered_workflow import Study,freeze_json,run
from src.utils.tempered_progress import TemperedProgress
from src.utils.gp_nonvar_model_checkpoint import save_model,load_model

class Quiet:
    def set(self,*args):
        pass

def small_fixture(ragged=False):
    rng = np.random.default_rng(377001)
    A = np.zeros((5, 4, 4))
    A[0] = .3*np.eye(4)
    A[:, 1, 0] = [.1, .06, .04, .03, .02]
    B, C = rng.normal(0, .05, (3, 4, 1)), rng.normal(size=(8, 4))
    Q, R = .5*np.eye(4), .6*np.eye(8)
    sim = generate_ssm_varx_p_data(A, B, rng.normal(size=(35, 1)), Q, R, C=C, burn_in=5, random_seed=377002)
    mask = np.zeros((4, 4), bool)
    mask[1, 0] = True
    data = {"A": A, "B": B, "C": C, "Q": Q, "R": R, "mask": mask, **{k: sim[k] for k in ("x", "y", "u")}}
    alpha = np.ones((4, 4))*5
    np.fill_diagonal(alpha, np.nan)
    support = select_support(alpha, A)
    support["rule_SHA256"] = "fixture"
    if ragged:
        rows = (np.array([0, 1]), np.array([1, 0, 2]), np.array([2, 0, 1, 3]), np.array([3, 0]))
        support["sources"] = rows
        support["retained"] = retained_mask(rows)
        support["initial_A"] = A.copy()
        support["initial_A"][:, ~support["retained"]] = 0
        support["initial_alpha"] = np.where(support["retained"], alpha, np.nan)
        from src.ssm.hybrid_gp_refit import array_hash
        support["initial_A_SHA256"] = array_hash(support["initial_A"])
        support["initial_alpha_SHA256"] = array_hash(support["initial_alpha"])
    return data, support

def metric_fixture():
    rows, supports, resources = [], [], []
    for n in range(9):
        supports.append({"network": n//3, "replicate": n%3, "active_retained": 10, "active_total": 10, "selected_offdiag": 20})
        for method in ("IND-DENSE", "IND-HARD-REFIT", "HYBRID-GP"):
            base, hard = method == "IND-DENSE", method == "IND-HARD-REFIT"
            row = {"network": n//3, "replicate": n%3, "method": method, "converged": True,
                "active_RMSE": 1. if base else .9 if hard else .8, "zero_RMSE": 1. if base else .8,
                "active_lag_shape_error": 1. if base else .9 if hard else .8,
                "active_spectral_gc_NRMSE": 1. if base else .95 if hard else .9,
                "A_norm_TPR": .8, "GC_TPR": .8, "A_norm_AUPRC": .7, "GC_AUPRC": .75,
                "global_correlation": .9, "smoothed_state_MSE": 1., "unstable_raw_final_fit": False}
            rows.append({"row": row})
            resources.append({"network": n//3, "replicate": n%3, "method": method, "wall_seconds": 2. if method == "HYBRID-GP" else 1.,
                "peak_RAM_bytes": 100, "resource_status": "WITHIN_CAPS"})
    return rows, supports, resources


def fixture():
    data,support=small_fixture(True)
    classes=np.full((4,4),4,dtype=np.int8)
    for i,row in enumerate(support['sources']):
        classes[i,i]=0
        for j in row:
            if j!=i:
                classes[i,j]=(i+j)%3+1
    support.update(provenance=classes,provenance_SHA256=array_hash(classes),rule_SHA256=SCREEN_SHA256)
    return data,support


def observations(method=METHODS[2],count=9):
    rows,_,costs=metric_fixture()
    rename={'IND-DENSE':'IND-DENSE','IND-HARD-REFIT':IDENTITY,'HYBRID-GP':method}
    selected=[]
    resources=[]
    for e in rows:
        row=e['row']
        if 3*row['network']+row['replicate']<count:
            row['method']=rename[row['method']]
            selected.append(e)
    for row in costs:
        if 3*row['network']+row['replicate']<count:
            row['method']=rename[row['method']]
            resources.append(row)
    return selected,resources


def fake_result(method,null_ratio=1.,spectral=.1,active=.15,shape=.2,passed=True,minimal=True,runtime=1.):
    return {'method_id':method,'passed':passed,'minimal_passed':minimal,
        'values':{'null_ratio':null_ratio,'spectral_reduction':spectral,'active_reduction':active,'lag_shape_reduction':shape},
        'resources':{'median_runtime_ratio':runtime}}


class KernelTests(unittest.TestCase):
    def test_exact_candidate_set_and_positive_definite_normalized_matrices(self):
        definitions=kernel_definitions()
        self.assertEqual(list(definitions),list(METHODS))
        self.assertEqual(len(definitions),12)
        for method,spec in definitions.items():
            for role in ('core','rescue'):
                K=np.array(spec[role+'_kernel'])
                self.assertTrue(np.all(np.linalg.eigvalsh(K)>0))
                self.assertAlmostEqual(np.trace(K),5 if method==IDENTITY else 5+5e-8)
        np.testing.assert_array_equal(definitions[IDENTITY]['core_kernel'],np.eye(5))
        with self.assertRaises(ValueError):
            definition('G8_UNREGISTERED')

    def test_current_kernel_reproduces_historical_arithmetic_exactly(self):
        from src.ssm.gp_group_ard import lag_kernel
        np.testing.assert_array_equal(definition(CURRENT)['core_kernel'],lag_kernel(5,4.,.6))
        lag=np.arange(5)
        D=np.diag(.6**lag)
        root=np.diag(.6**(lag/2))
        R0=np.exp(-abs(lag[:,None]-lag[None,:])/4)
        for method,eta in zip(METHODS[1:6],(0.,.25,.5,.75,1.)):
            np.testing.assert_allclose(definition(method)['core_kernel'],normalize(root@((1-eta)*np.eye(5)+eta*R0)@root),rtol=0,atol=2e-15)
        np.testing.assert_array_equal(definition(METHODS[1])['core_kernel'],normalize(D))

    def test_SS2_diagonal_decay_and_signed_DC_congruence(self):
        ss2=np.asarray(definition(METHODS[6])['core_kernel'])-1e-8*np.eye(5)
        np.testing.assert_allclose(np.diag(ss2)[1:]/np.diag(ss2)[:-1],.6)
        sign=np.diag([1,-1,1,-1,1])
        np.testing.assert_allclose(definition(METHODS[7])['core_kernel'],sign@np.asarray(definition(CURRENT)['core_kernel'])@sign,atol=2e-15,rtol=0)

    def test_provenance_specific_definitions_do_not_change_core(self):
        specs=kernel_definitions()
        for method,rescue in zip(METHODS[8:11],METHODS[1:4]):
            np.testing.assert_array_equal(specs[method]['core_kernel'],specs[CURRENT]['core_kernel'])
            np.testing.assert_array_equal(specs[method]['rescue_kernel'],specs[rescue]['core_kernel'])
        np.testing.assert_array_equal(specs[METHODS[11]]['core_kernel'],specs[METHODS[6]]['core_kernel'])


class RefitTests(unittest.TestCase):
    def test_identity_and_current_refits_are_bitwise_equal_to_37F(self):
        data,support=fixture()
        cfg=configuration()
        cfg['maximum_iterations']=3
        for method,previous in ((IDENTITY,'IND-HARD-REFIT'),(CURRENT,'HYBRID-GP')):
            a,b=make_model(data,method,cfg,support),old_model(data,previous,cfg,support)
            a.fit_latent(data['y'],data['u'])
            b.fit_latent(data['y'],data['u'])
            np.testing.assert_array_equal(a.A_mean_matrices_,b.A_mean_matrices_)
            np.testing.assert_array_equal(a.alpha_mean_,b.alpha_mean_)
            self.assertEqual([r['ELBO'] for r in a.history_],[r['ELBO'] for r in b.history_])

    def test_mixed_kernel_posterior_and_alpha_match_direct_conjugate_calculation(self):
        data,support=fixture()
        model=make_model(data,METHODS[9],configuration(),support)
        model.initialize_regression()
        initial_alpha=model.alpha_mean_.copy()
        rng=np.random.default_rng(379001)
        X=rng.normal(size=(40,20))
        stats={'S_zz':X.T@X,'S_zx':rng.normal(size=(20,4)),'S_xx':np.ones(4)*100,'n_transitions':40}
        model._update_q_A(stats)
        for target,sources in enumerate(support['sources']):
            cols=model._columns(target)
            precision=stats['S_zz'][np.ix_(cols,cols)]/.5
            for source in sources:
                index=np.searchsorted(cols,model._source_columns(source))
                K=np.array(model.kernel_definition_['rescue_kernel' if support['provenance'][target,source]==3 else 'core_kernel'])
                block=1e-4*np.eye(5) if target==source else initial_alpha[target,source]*np.linalg.inv(K)
                precision[np.ix_(index,index)]+=block
            precision+=1e-8*np.eye(len(cols))
            expected=np.linalg.solve(precision,stats['S_zx'][cols,target]/.5)
            np.testing.assert_allclose(model._beta_means_[target,cols],expected,rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(model.A_row_covariances_[target][np.ix_(cols,cols)],np.linalg.inv(precision),rtol=1e-12,atol=1e-12)
        model._update_q_alpha()
        for target,sources in enumerate(support['sources']):
            for source in sources:
                if target==source:
                    continue
                cols=model._source_columns(source)
                K=np.array(model.kernel_definition_['rescue_kernel' if support['provenance'][target,source]==3 else 'core_kernel'])
                mean=model._beta_means_[target,cols]
                cov=model.A_row_covariances_[target][np.ix_(cols,cols)]
                rate=.001+.5*(mean@np.linalg.solve(K,mean)+np.trace(np.linalg.solve(K,cov)))
                self.assertAlmostEqual(model.alpha_mean_[target,source],2.501/rate)
        # Independent normal/Gamma log-density and entropy calculations validate
        # the edge-specific log determinant as well as the precision terms.
        expected=0.
        for target,sources in enumerate(support['sources']):
            cols=model._columns(target)
            mu=model._beta_means_[target,cols]
            cov=model.A_row_covariances_[target][np.ix_(cols,cols)]
            G=stats['S_zz'][np.ix_(cols,cols)]
            sse=stats['S_xx'][target]-2*mu@stats['S_zx'][cols,target]+mu@G@mu+np.trace(G@cov)
            expected-=.5*(40*np.log(2*np.pi*.5)+sse/.5)
            expected+=multivariate_normal(cov=cov).entropy()
            for source in sources:
                index=np.searchsorted(cols,model._source_columns(source))
                mean,block=mu[index],cov[np.ix_(index,index)]
                if source==target:
                    expected+=multivariate_normal(cov=np.eye(5)/1e-4).logpdf(mean)-.5*1e-4*np.trace(block)
                    continue
                K=np.array(model.kernel_definition_['rescue_kernel' if support['provenance'][target,source]==3 else 'core_kernel'])
                a,b=model.alpha_shape_[target,source],model.alpha_rate_[target,source]
                ea,elog=a/b,digamma(a)-np.log(b)
                expected+=multivariate_normal(cov=K/ea).logpdf(mean)-.5*ea*np.trace(np.linalg.solve(K,block))+2.5*(elog-np.log(ea))
                expected+=.001*np.log(.001)-gammaln(.001)+(.001-1)*elog-.001*ea+gamma(a,scale=1/b).entropy()
        self.assertAlmostEqual(model.regression_elbo(stats),expected,places=8)

    def test_mixed_kernel_full_latent_resume_keeps_support_and_provenance(self):
        data,support=fixture()
        cfg=configuration()
        cfg['maximum_iterations']=4
        full=make_model(data,METHODS[11],cfg,support)
        full.fit_latent(data['y'],data['u'])
        cfg['maximum_iterations']=2
        partial=make_model(data,METHODS[11],cfg,support)
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'model.pkl'
            partial.fit_latent(data['y'],data['u'],lambda m:save_model(m,p,'fixture'))
            resumed=load_model(p,'fixture')
            self.assertFalse(resumed.provenance_.flags.writeable)
            self.assertTrue(all(not r.flags.writeable for r in resumed.active_sources))
            resumed.max_iter=4
            resumed.fit_latent(data['y'],data['u'])
        np.testing.assert_array_equal(full.A_mean_matrices_,resumed.A_mean_matrices_)
        np.testing.assert_array_equal(full.alpha_mean_,resumed.alpha_mean_)
        np.testing.assert_array_equal(np.asarray(full.A_mean_matrices_)[:,~support['retained']],0)
        self.assertGreaterEqual(full.actual_smoother_calls_,5)


class ScreenAndDiagnosticTests(unittest.TestCase):
    def test_confirmation_uses_exactly_the_two_frozen_scores(self):
        rng=np.random.default_rng(379002)
        X=rng.normal(size=(150,100))
        G,H=X.T@X,rng.normal(size=(100,20))
        alpha=np.full((20,20),3.)
        np.fill_diagonal(alpha,np.nan)
        values=frozen_screen_scores(alpha,G,H)
        previous=score_values(alpha,np.zeros((5,20,20)),G,H)
        self.assertEqual(set(values['scores']),{'ALPHA','MOMENT'})
        for score in values['scores']:
            np.testing.assert_allclose(values['scores'][score],previous['scores'][score],rtol=1e-14,atol=1e-14)
            np.testing.assert_array_equal(values['ranks'][score],previous['ranks'][score])
        support=make_support(alpha,np.zeros((5,20,20)),values,screen_rule(),SCREEN_SHA256)
        classes=support['provenance']
        self.assertTrue(np.all((classes==0)==np.eye(20,dtype=bool)))
        np.testing.assert_array_equal(classes!=4,support['retained'])

    def test_dominance_uses_positive_excess_and_literal_50pct_ties(self):
        hybrid=[{'provenance_class':c,'null_coefficient_SSE':s} for c,s in zip((1,2,3),(3,3,0))]
        identity=[{'provenance_class':c,'null_coefficient_SSE':1} for c in (1,2,3)]
        result=excess_decomposition(hybrid,identity)
        self.assertEqual([r['positive_excess_fraction'] for r in result],[.5,.5,0])
        self.assertEqual(sum(r['dominant'] for r in result),2)
        result=excess_decomposition(identity,hybrid)
        self.assertEqual(result[2]['positive_excess_fraction'],1.)
        self.assertEqual(sum(r['dominant'] for r in excess_decomposition(identity,identity)),0)

    def test_phase0_is_zero_fit_zero_smoothing_and_resumable(self):
        data,support=fixture()
        def provider(n,r):
            fits={}
            for method,scale in ((IDENTITY,1.),(CURRENT,1.2)):
                A=support['initial_A']*scale
                fit={'A':A,'retained':support['retained'],'alpha_mean':support['initial_alpha'],
                     'evaluation':{'integrated_GC_scores':np.zeros((4,4))}}
                fits[method]={'fit':fit}
            return {'data':data,'support':support,'fits':fits,'audit':{'network':n,'replicate':r}}
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/STAGES['D0']).mkdir()
            cfg=configuration()
            with (patch('src.ssm.gp_moment_meg.MomentMEG.fit_latent',side_effect=AssertionError('fit')),
                  patch('src.ssm.gp_moment_meg.MomentMEG.smooth',side_effect=AssertionError('smoothing')),
                  patch('src.stats.tempered_metrics.production_spectra',side_effect=AssertionError('GC'))):
                value=run_diagnostic(root,cfg,'fixture',Quiet(),provider)
                second=run_diagnostic(root,cfg,'fixture',Quiet(),lambda *args:self.fail('recomputed case'))
            self.assertEqual(value,second)
            self.assertEqual(value['new_model_fits'],0)
            self.assertEqual(value['new_Kalman_RTS_passes'],0)
            self.assertEqual(value['new_GC_calls'],0)
            self.assertEqual(value['datasets'],9)

    def test_real_37F_identity_current_support_and_rule_hashes_match(self):
        value=load_development(370100,0)
        self.assertEqual(file_hash(SCREEN_PATH),SCREEN_SHA256)
        self.assertTrue(all(v['fit']['converged'] for v in value['fits'].values()))
        self.assertEqual(value['support']['provenance_SHA256'],array_hash(value['support']['provenance']))
        with self.assertRaisesRegex(ValueError,'confirmation'):
            load_development(370106,0)


class GateTests(unittest.TestCase):
    def test_active_improvement_is_mandatory_even_when_lag_and_GC_pass(self):
        rows,cost=observations()
        for e in rows:
            if e['row']['method']==METHODS[2]:
                e['row'].update(active_RMSE=.99,active_lag_shape_error=.8,active_spectral_gc_NRMSE=.8)
        result=assess(rows,METHODS[2],runtime=cost)
        self.assertFalse(result['checks']['active_gate'])
        self.assertTrue(result['checks']['additional_benefit'])
        self.assertFalse(result['passed'])

    def test_exact_null_and_active_limits_and_no_extra_AUPRC_gate(self):
        rows,cost=observations()
        for e in rows:
            if e['row']['method']==METHODS[2]:
                e['row'].update(zero_RMSE=1.1,active_RMSE=.9,A_norm_AUPRC=0.,GC_AUPRC=0.)
        result=assess(rows,METHODS[2],runtime=cost)
        self.assertTrue(result['passed'])
        for e in rows:
            if e['row']['method']==METHODS[2]:
                e['row']['zero_RMSE']=1.10001
        self.assertFalse(assess(rows,METHODS[2],runtime=cost)['checks']['null_gate'])

    def test_triage_relaxed_limits_are_separate_from_final_gates(self):
        rows,cost=observations(count=3)
        for e in rows:
            if e['row']['method']==METHODS[2]:
                e['row'].update(zero_RMSE=1.14,active_RMSE=.91)
        self.assertTrue(assess(rows,METHODS[2],3,True,cost)['passed'])
        self.assertFalse(assess(rows,METHODS[2],3,False,cost)['passed'])

    def test_triage_cap_tie_order_and_minimum_survivor_fallback(self):
        results=[fake_result(method,null_ratio=1.+i*.01) for i,method in enumerate(METHODS[1:])]
        ids,route=select_survivors(results)
        self.assertEqual(len(ids),4)
        self.assertEqual(route,'strict')
        a=fake_result(METHODS[1],null_ratio=1.,spectral=.1)
        b=fake_result(METHODS[2],null_ratio=1.+5e-5,spectral=.2)
        self.assertEqual(rank_triage([a,b])[0]['method_id'],METHODS[2])
        a.update(passed=False)
        b.update(passed=False)
        ids,route=select_survivors([a,b])
        self.assertEqual(len(ids),2)
        self.assertEqual(route,'minimum_survivor_fallback')
        b['minimal_passed']=False
        self.assertEqual(select_survivors([a,b])[0],[])

    def test_winner_null_tie_is_strict_two_percent_then_spectral(self):
        a=fake_result(METHODS[1],null_ratio=1.,spectral=.1)
        b=fake_result(METHODS[2],null_ratio=1.019,spectral=.2)
        self.assertEqual(select_winner([a,b])['method_id'],METHODS[2])
        b['values']['null_ratio']=1.02
        self.assertEqual(select_winner([a,b])['method_id'],METHODS[1])
        a['passed']=False
        b['passed']=False
        self.assertIsNone(select_winner([a,b]))

    def test_resource_ratios_pair_all_nine_replicates_and_missing_fits_fail(self):
        rows,cost=observations()
        for r in cost:
            if r['method']==METHODS[2]:
                r['wall_seconds']=2. if r['replicate']<2 else 20.
        result=assess(rows,METHODS[2],runtime=cost)
        self.assertEqual(result['resources']['median_runtime_ratio'],2.)
        rows[-1]['row']['converged']=False
        with self.assertRaisesRegex(RuntimeError,'PRIMARY_FIT_INCOMPLETE'):
            assess(rows,METHODS[2],runtime=cost)

    def test_four_metric_bootstrap_uses_predeclared_method_index(self):
        rows,_=observations()
        first=bootstrap(rows,METHODS[2])
        self.assertEqual(first,bootstrap(rows,METHODS[2]))
        self.assertEqual(len(first),4)
        self.assertEqual(first[0]['seed'],3790002)
        self.assertEqual(first[0]['resamples'],5000)


class OperationalTests(unittest.TestCase):
    def test_metadata_rekey_changes_only_the_checkpoint_header(self):
        import pickle
        from src.utils.tempered_reference_repair import rekey_envelope,OLD_DIGEST
        value={'A':np.arange(30.).reshape(5,2,3),'payload_digest_string':OLD_DIGEST.encode().decode()}
        raw=pickle.dumps({'configuration_digest':OLD_DIGEST,'value':value},protocol=pickle.HIGHEST_PROTOCOL)
        target='f'*64
        changed=rekey_envelope(raw,OLD_DIGEST,target)
        position=raw.find(OLD_DIGEST.encode())
        self.assertEqual(raw[position+64:],changed[position+64:])
        decoded=pickle.loads(changed)
        self.assertEqual(decoded['configuration_digest'],target)
        self.assertEqual(decoded['value']['payload_digest_string'],OLD_DIGEST)
        np.testing.assert_array_equal(decoded['value']['A'],value['A'])

    def test_metadata_rekey_rejects_a_digest_memoized_inside_the_payload(self):
        import pickle
        from src.utils.tempered_reference_repair import rekey_envelope,OLD_DIGEST
        raw=pickle.dumps({'configuration_digest':OLD_DIGEST,'value':{'shared':OLD_DIGEST}},protocol=pickle.HIGHEST_PROTOCOL)
        with self.assertRaisesRegex(ValueError,'scientific payload'):
            rekey_envelope(raw,OLD_DIGEST,'f'*64)

    def test_pre_fit_metadata_migration_preserves_units_and_is_idempotent(self):
        from src.utils.tempered_reference_repair import repair,OLD_DIGEST,OLD_WORKFLOW_SHA,WORKFLOW,REPAIR
        from src.utils.gp_nonvar_io import checkpoint_save
        from src.stats.tempered_support import configuration_digest
        cfg=configuration()
        old=copy.deepcopy(cfg)
        old['implementation_hashes'][WORKFLOW]=OLD_WORKFLOW_SHA
        old['implementation_hashes'].pop(REPAIR)
        self.assertEqual(configuration_digest(old),OLD_DIGEST)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            atomic_json(old,root/'experiment_config.json')
            for name in STAGES.values():
                atomic_json(old,root/name/'config.json')
            path=root/'artifacts/D0_370100_0.pkl'
            value={'numbers':np.arange(10.)}
            checkpoint_save(value,path,OLD_DIGEST)
            atomic_json({'SHA256':file_hash(path)},path.with_suffix('.sha256.json'))
            raw=path.read_bytes()
            result=repair(root)
            self.assertTrue(result['completed'])
            self.assertTrue(result['numerical_configuration_unchanged'])
            new_digest=configuration_digest(cfg)
            restored=unit(root,new_digest,'D0_370100_0')
            np.testing.assert_array_equal(restored['numbers'],value['numbers'])
            self.assertEqual((Path(result['backup_directory'])/'artifacts/D0_370100_0.pkl').read_bytes(),raw)
            self.assertEqual(result,repair(root))

    def test_metadata_migration_refuses_changed_numerical_settings(self):
        from src.utils.tempered_reference_repair import repair,OLD_WORKFLOW_SHA,WORKFLOW,REPAIR
        cfg=configuration()
        old=copy.deepcopy(cfg)
        old['implementation_hashes'][WORKFLOW]=OLD_WORKFLOW_SHA
        old['implementation_hashes'].pop(REPAIR)
        changed=copy.deepcopy(cfg)
        changed['maximum_iterations']=1199
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            atomic_json(old,root/'experiment_config.json')
            with patch('src.utils.tempered_reference_repair.configuration',return_value=changed):
                with self.assertRaisesRegex(ValueError,'numerical settings'):
                    repair(root)
            self.assertEqual(json.loads((root/'experiment_config.json').read_text()),old)

    def test_archived_dense_baseline_without_GC_arrays_is_reused_without_fitting(self):
        cfg=configuration()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/STAGES['DEV']).mkdir()
            study=Study(root,cfg,'fixture',Quiet())
            with (patch('src.stats.tempered_workflow.run_job',side_effect=AssertionError('baseline refit')),
                  patch('src.stats.tempered_metrics.production_spectra',side_effect=AssertionError('new GC')),
                  patch('src.stats.tempered_workflow.edge_diagnostics',side_effect=AssertionError('unneeded baseline provenance'))):
                value,_=study.method_result('DEV',370100,0,'IND-DENSE')
            original=study.references(370100,0)['fits']['IND-DENSE']['fit']['evaluation']
            self.assertNotIn('integrated_GC_scores',original)
            self.assertNotIn('null_by_provenance',value['evaluation'])
            for key in ('active_RMSE','zero_RMSE','active_lag_shape_error','active_spectral_gc_NRMSE','A_norm_AUPRC','GC_AUPRC'):
                self.assertEqual(value['evaluation']['row'][key],original['row'][key])
            self.assertTrue(value['converged'])

    def test_reference_and_triage_anchor_reuse_never_launches_a_worker(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            cfg=configuration()
            study=Study(root,cfg,'fixture',Quiet())
            for phase in ('T','DEV'):
                (root/STAGES[phase]).mkdir()
            with (patch('src.stats.tempered_workflow.run_job',side_effect=AssertionError('unnecessary fit')),
                  patch('src.stats.tempered_metrics.production_spectra',side_effect=AssertionError('unnecessary GC'))):
                a,_=study.method_result('T',370100,0,IDENTITY)
                source=root/'artifacts'/f'DEV_370100_0_{IDENTITY}.pkl'
                before=(file_hash(source),source.stat().st_mtime_ns)
                b,_=study.method_result('DEV',370100,0,IDENTITY)
                self.assertEqual(before,(file_hash(source),source.stat().st_mtime_ns))
                c,_=study.method_result('T',370100,0,CURRENT)
            np.testing.assert_array_equal(a['A'],b['A'])
            self.assertEqual(a['support_SHA256'],c['support_SHA256'])
            self.assertEqual(study.done,2)

    def test_failed_triage_or_development_never_opens_confirmation(self):
        cfg=configuration()
        for triage_ok,expected in ((False,'KERNEL_FAMILY_NOT_PROMISING'),(True,'NO_KERNEL_RESOLVES_NULL_ACTIVE_TRADEOFF')):
            with tempfile.TemporaryDirectory() as folder:
                with (patch('src.stats.tempered_workflow.initialize',return_value=(cfg,'fixture')),
                      patch('src.stats.tempered_workflow.run_diagnostic',return_value={}),
                      patch.object(Study,'triage',return_value=triage_ok),patch.object(Study,'development',return_value=False) as dev,
                      patch.object(Study,'confirmation',side_effect=AssertionError('confirmation opened')),
                      patch('src.stats.tempered_reporting.finalize') as final):
                    self.assertEqual(run(folder,Quiet()),expected)
                    self.assertEqual(dev.call_count,int(triage_ok))
                    self.assertEqual(final.call_args.args[1],expected)

    def test_confirmation_support_failure_precedes_truth_GC_or_restricted_fits(self):
        from types import SimpleNamespace
        data,_=fixture()
        sources=tuple(np.array([i]) for i in range(4))
        support={'sources':sources,'provenance':np.where(np.eye(4,dtype=bool),0,4),'initial_A_SHA256':'a','initial_alpha_SHA256':'b'}
        selector={'model':SimpleNamespace(),'converged':True,'n_iter':3,'final_radius':.8,'component_seconds':{},
            'last_iteration':{'spectral_radius_before_projection':.8,'stability_projection':False},
            'A':data['A'],'alpha_mean':np.ones((4,4)),'screen_values':{}}
        cost={'wall_seconds':1.,'CPU_seconds':1.,'peak_RAM_bytes':100,'resource_status':'WITHIN_CAPS'}
        cfg=configuration()
        seen=[]
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/STAGES['DEV']).mkdir()
            (root/STAGES['CONF']).mkdir()
            study=Study(root,cfg,'fixture',Quiet())
            study.selected={'selected':True,'method_id':METHODS[2]}
            study.selected_SHA256=freeze_json(root/STAGES['DEV']/'selected_kernel.json',study.selected)
            def job(*args):
                specification=args[3]
                self.assertTrue(specification['selector_only'])
                self.assertEqual(specification['method'],'IND-DENSE')
                seen.append(specification['meta']['network'])
                return selector,cost
            with (patch('src.stats.tempered_workflow.small_dataset',return_value={'data':data}),
                  patch('src.stats.tempered_workflow.run_job',side_effect=job),
                  patch('src.stats.tempered_workflow.make_support',return_value=support),
                  patch('src.stats.tempered_workflow.production_spectra',side_effect=AssertionError('premature GC'))):
                self.assertEqual(study.confirmation(),'KERNEL_DEVELOPMENT_SUCCESS_SCREEN_NOT_CONFIRMED')
            self.assertEqual(len(seen),9)
            self.assertEqual(study.gates['CONF']['stage_event'],'FROZEN_37F_SCREEN_NOT_CONFIRMED')
            self.assertEqual(len(study.records['CONF']['evaluations']),0)

    def test_early_stop_writes_required_outputs_and_single_primary_status(self):
        from src.stats.tempered_reporting import write_specification,write_kernels,finalize
        cfg=configuration()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for name in STAGES.values():
                (root/name).mkdir()
                atomic_json(cfg,root/name/'config.json')
            (root/'plots').mkdir()
            atomic_json(cfg,root/'experiment_config.json')
            atomic_json({},root/'historical_reference_metrics.json')
            atomic_json({},root/'historical_input_hashes.json')
            write_specification(root)
            write_kernels(root,cfg)
            study=Study(root,cfg,'fixture',Quiet())
            study.diagnostic={'excess_decomposition':[{'provenance_class':i,'dominant':False} for i in (1,2,3)],
                'lag_sign':{'OSCILLATORY_LAG_STRUCTURE_MATERIAL':False},'active_distribution':[]}
            study.gates['T']={'passed':False,'survivors':[]}
            def verify(path):
                atomic_json({'passed':True},path/'noninterference_verification.json')
            with patch('src.stats.tempered_reporting.verify_history',side_effect=verify):
                finalize(study,'KERNEL_FAMILY_NOT_PROMISING')
            marker=json.loads((root/'_COMPLETED.json').read_text())
            self.assertEqual(marker['primary_status'],'KERNEL_FAMILY_NOT_PROMISING')
            self.assertFalse(marker['all_requested_stages_executed'])
            self.assertIn('NOT_RUN',(root/STAGES['CONF']/'fit_summary.csv').read_text())
            self.assertTrue((root/'execution_report.md').read_text().endswith('gains.\n'))

    def test_frozen_selections_cannot_be_changed(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'selected.json'
            first=freeze_json(path,{'method_id':METHODS[1]})
            self.assertEqual(first,freeze_json(path,{'method_id':METHODS[1]}))
            path.write_text('{}')
            with self.assertRaisesRegex(ValueError,'Frozen'):
                freeze_json(path,{'method_id':METHODS[1]})

    def test_progress_is_one_line_and_keeps_iteration_visible(self):
        stream=io.StringIO()
        with patch('src.utils.tempered_progress.shutil.get_terminal_size',return_value=os.terminal_size((80,24))):
            with TemperedProgress(stream=stream,interval=100) as bar:
                for n in range(5):
                    bar.set('T 370100 r1 P3_DC_CORE_TDC050_RESCUE iter 57/1200',n)
        text=stream.getvalue()
        self.assertEqual(text.count('\n'),1)
        self.assertIn('57/1200',text)
        self.assertTrue(all(len(line.rstrip('\n'))<=79 for line in text.split('\r')))

    def test_worker_resume_support_and_winner_guards(self):
        data,support=fixture()
        cfg=configuration()
        cfg.update(maximum_iterations=2,n_frequencies=8)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for name in ('logs','artifacts','checkpoints'):
                (root/name).mkdir()
            rule=root/'screen.json'
            rule.write_bytes(SCREEN_PATH.read_bytes())
            unit(root,'fixture','data',lambda:{'data':data})
            unit(root,'fixture','support',lambda:{'support':support})
            unit(root,'fixture','truth',lambda:production_spectra(data['A'],data['Q'],np.linspace(0,np.pi,8)))
            job={'kind':'fit','config':cfg,'data_name':'data','support_name':'support','method':METHODS[8],'truth_spectrum_name':'truth',
                'rule_artifact':str(rule),'rule_SHA256':SCREEN_SHA256,'meta':{'network':1,'replicate':0,'method':METHODS[8]}}
            value,cost=run_job(root,'fixture','fit',job,Quiet())
            self.assertEqual(cost['resource_status'],'WITHIN_CAPS')
            self.assertEqual(value['support_SHA256'],file_hash(root/'artifacts/support.pkl'))
            self.assertEqual(len(value['evaluation']['null_by_provenance']),3)
            with patch('src.stats.tempered_jobs.subprocess.Popen',side_effect=AssertionError('duplicate fit')):
                cached,_=run_job(root,'fixture','fit',job,Quiet())
            np.testing.assert_array_equal(cached['A'],value['A'])
            selected=root/'selected.json'
            atomic_json({'method_id':METHODS[8]},selected)
            job.update(selected_kernel_artifact=str(selected),selected_kernel_SHA256=file_hash(selected),method=METHODS[9])
            with self.assertRaisesRegex(ValueError,'Only the frozen'):
                check_frozen(job)
            job['method']=METHODS[8]
            selected.write_text('{}')
            with self.assertRaisesRegex(ValueError,'Frozen development kernel'):
                check_frozen(job)


if __name__=='__main__':
    unittest.main()
