"""Scientific invariants of the separate 36B covariance diagnosis."""
import os
for _name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "1"

import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from src.stats.edge_orthogonal_uq import all_edge_sandwich,fisher_row_moments,hac_meat
from src.stats.joint_edge_geometry import (
    BASE,CENTERED,PENBAL,DIAG,eigen_geometry,shrink_correlation,floor_covariance,
    apply_oracle,score_hac_audit,row_prior_gradient,pilot_covariance,select_ordered)
from src.stats.joint_edge_curvature import group_bread_audit,innovations_group_audit
from src.stats.joint_edge_diagnosis_workflow import analysis_job,freeze_development
from src.stats.edge_uq_validation import small_score_case,smooth_at
from src.utils.edge_uq_experiment_support import checkpoint_save,checkpoint_load,configuration_digest


class GeometryTests(unittest.TestCase):
    def temporary(self):
        root = Path("results/experiment_36b_joint_edge_covariance_diagnosis")
        root.mkdir(parents=True,exist_ok=True)
        return tempfile.TemporaryDirectory(dir=root)

    def test_rho_preserves_every_marginal_variance_and_endpoints(self):
        rng = np.random.default_rng(36)
        a = rng.normal(size=(3,4,5,5))
        v = a @ a.swapaxes(-1,-2)+np.eye(5)
        for rho in (0,.25,.5,.75,1.):
            corrected = shrink_correlation(v,rho)
            np.testing.assert_array_equal(np.diagonal(corrected,axis1=-2,axis2=-1),np.diagonal(v,axis1=-2,axis2=-1))
            self.assertTrue(np.all(np.linalg.eigvalsh(corrected)>0))
        np.testing.assert_array_equal(shrink_correlation(v,0),v)
        np.testing.assert_array_equal(shrink_correlation(v,1),np.eye(5)*np.diagonal(v,axis1=-2,axis2=-1)[...,None,:])

    def test_floor_uses_p5_not_number_of_sources_and_mahalanobis_decomposes(self):
        v = np.broadcast_to(np.diag([5.,4.,3.,2.,.001]),(3,4,5,5)).copy()
        adjusted = floor_covariance(v,.1)
        np.testing.assert_allclose(np.linalg.eigvalsh(adjusted)[...,0],.1*np.trace(v,axis1=-2,axis2=-1)/5)
        error = np.array([.1,.2,.3,.4,1.])
        g = eigen_geometry(v[0,0],error)
        self.assertAlmostEqual(g["D2"],float(error @ np.linalg.solve(v[0,0],error)))
        self.assertAlmostEqual(sum(g[f"D2_fraction_{k}"] for k in range(1,6)),1.)
        self.assertGreater(g["D2_fraction_smallest"],.99)

    def test_profile_prior_uses_same_projection_and_penalty_balanced_equals_centering_at_stationarity(self):
        rng = np.random.default_rng(100)
        p,m,T = 5,2,80
        d = p*m
        design = rng.normal(size=(T,d))
        H = design.T @ design
        alpha = np.array([[np.nan,3.],[4.,np.nan]])
        model = SimpleNamespace(na=p,n_states=m,alpha_mean_=alpha,diagonal_prior_precision=.1,posterior_jitter=0.)
        beta = rng.normal(size=(m,d))*.1
        model._pack_A = lambda:beta
        scores = np.empty((m,T,d))
        for i in range(m):
            prior = row_prior_gradient(model,i)
            centered = rng.normal(size=(T,d))
            scores[i] = centered-centered.mean(axis=0)-prior/T
        information = np.broadcast_to(H,(m,d,d)).copy()
        result,*_ = all_edge_sandwich(scores,information,beta,p,m,0,"A",(10,))
        cov = np.empty((m,m,p,p))
        for i in range(m):
            for j in range(m):
                cov[i,j] = result[i,j,10]["covariance"]
        bundle = {"model":model,"data":{"mask":~np.eye(m,dtype=bool)},
            "methods":{"M2-A":{"covariance":cov}},"inference":{"information":information,"moments":{"scores":scores}}}
        variants,score,stationarity,meat,*_ = score_hac_audit(bundle)
        np.testing.assert_allclose(variants[CENTERED],variants[PENBAL],atol=1e-13,rtol=1e-12)
        self.assertLess(max(r["relative_stationarity_residual"] for r in stationarity),1e-12)
        columns = np.arange(p)*m+1
        nuisance = np.setdiff1d(np.arange(d),columns)
        projection = np.linalg.solve(H[np.ix_(nuisance,nuisance)],H[np.ix_(nuisance,columns)]).T
        prior = row_prior_gradient(model,0)
        expected = prior[columns]-projection @ prior[nuisance]
        row = next(r for r in stationarity if r["target"]==0)
        np.testing.assert_allclose([row[f"S_prior_{k}"] for k in range(1,6)],expected)

    def test_oracle_congruence_and_equal_network_whitened_average(self):
        V = np.diag([1.,2.,3.,4.,5.])
        C = np.diag([2.,3.,4.,5.,6.])
        np.testing.assert_allclose(apply_oracle(V,C),V @ C)
        metric = {"loss":1.,"zero_FPR":.05,"active_median_interval_width":1.,
                  "active_marginal_coverage":.95,"active_zSD":1.}
        analyses = []
        for n in range(6):
            analyses.append({"C_white":np.eye(5)*(n+1),"metrics":{name:metric for name in
                (BASE,CENTERED,PENBAL,"M2-A-RHO-0-db","M2-A-RHO-1-db","M2-A-FLOOR-0-db","M2-A-FLOOR-0.1-db")}})
        freeze = freeze_development(analyses,{"rho_grid":[0.,1.],"epsilon_grid":[0.,.1],"development_network_ids":list(range(6))},"test")
        np.testing.assert_allclose(freeze["C_white_dev"],3.5*np.eye(5))
        self.assertEqual(freeze["rho"],0.)
        self.assertEqual(freeze["epsilon"],0.)
        self.assertFalse(freeze["confirmation_used_for_tuning"])

    def test_pilot_raw_and_OAS_on_same_unbiased_scale(self):
        rng = np.random.default_rng(110)
        x = rng.normal(size=(16,5)) @ np.diag([1,2,3,4,5])
        raw,shrunk,alpha = pilot_covariance(x)
        expected = np.cov(x,rowvar=False,ddof=1)
        np.testing.assert_allclose(raw,expected)
        self.assertAlmostEqual(np.trace(raw),np.trace(shrunk))
        tr,sq = np.trace(raw),np.sum(raw*raw)
        expected_alpha = min(1,((1-2/5)*sq+tr*tr)/((16+1-2/5)*(sq-tr*tr/5)))
        self.assertAlmostEqual(alpha,expected_alpha)
        self.assertTrue(np.all(np.linalg.eigvalsh(shrunk)>0))

    def test_fixed_nuisance_FD_curvature_and_innovations_total_gradient(self):
        data = small_score_case(T=28)
        data["mask"] = np.any(data["A"] != 0,axis=0)&~np.eye(3,dtype=bool)
        sm = smooth_at(data)
        moments = fisher_row_moments(sm,data["u"],data["A"],data["B"],data["Q"])
        model = SimpleNamespace(na=5,n_states=3,A_mean_matrices_=data["A"],B_matrices=data["B"],Q=data["Q"])
        bundle = {"model":model,"data":data,"inference":{"moments":moments,"information":moments["complete_information"]}}
        with self.temporary() as name:
            root = Path(name)
            source = root/"source.pkl"
            checkpoint_save(bundle,source,"source")
            path = group_bread_audit(source,"source",360100,1,0,root,"test")
            result = checkpoint_load(path,"test")[-1]["record"]
            H = np.array([[result[f"H_FD_{a}_{b}"] for b in range(1,6)] for a in range(1,6)])
            direction = np.array([1.,.2,-.1,.3,.5])
            eps = 3e-4
            values = []
            for sign in (-1,0,1):
                A = data["A"].copy()
                A[:,1,0] += sign*eps*direction
                values.append(smooth_at(data,A=A)["log_likelihood"])
            expected = -(values[2]-2*values[1]+values[0])/eps**2
            self.assertAlmostEqual(float(direction @ H @ direction)/expected,1.,places=4)
            rows = innovations_group_audit(bundle,1,0,root,"test")
            self.assertTrue(all(r["total_gradient_pass"] for r in rows))
            self.assertTrue(rows[-1]["temporal_comparison_accepted"])

    def test_whole_network_analysis_reuses_small_saved_fit_and_preserves_A_and_center(self):
        from src.utils.edge_uq_experiment_support import load_pickle
        source = Path("results/experiment_36a_scalable_edge_uq/verified_smoke/artifacts/network_360100.pkl")
        saved = load_pickle(source)
        before = source.stat().st_mtime_ns
        config = {"rho_grid":[0.,.25,.5,.75,1.],"epsilon_grid":[0.,.01,.025,.05,.1]}
        with self.temporary() as name:
            path = analysis_job(source,saved["configuration_digest"],360100,name,"test",config)
            result = checkpoint_load(path,"test")
            np.testing.assert_array_equal(result["pack"]["point"],saved["value"]["model"].A_mean_matrices_)
            np.testing.assert_array_equal(result["pack"]["center"],saved["value"]["methods"]["M2-A-db"]["center"])
            self.assertEqual(source.stat().st_mtime_ns,before)
            self.assertEqual(len(result["metrics"]),14)
            self.assertTrue(np.isfinite(result["C_white"]).all())

    def test_reporting_writes_every_diagnostic_plot_without_refitting(self):
        from src.stats.joint_edge_diagnosis_reporting import finish
        from src.stats.joint_edge_geometry import geometry_difference
        from src.utils.edge_uq_experiment_support import load_pickle
        source = Path("results/experiment_36a_scalable_edge_uq/verified_smoke/artifacts/network_360100.pkl")
        saved = load_pickle(source)
        config = {"rho_grid":[0.,.25,.5,.75,1.],"epsilon_grid":[0.,.01,.025,.05,.1],
                  "development_network_ids":list(range(360100,360106)),"confirmation_network_ids":list(range(360106,360112))}
        with self.temporary() as name:
            root = Path(name)
            dev_path = analysis_job(source,saved["configuration_digest"],360100,root,"test",config)
            template = checkpoint_load(dev_path,"test")
            freeze = freeze_development([template]*6,config,"test")
            bundle = saved["value"]
            bundle["meta"] = {**bundle["meta"],"split":"confirmation","true_network_id":360106}
            conf_source = root/"toy_confirmation.pkl"
            checkpoint_save(bundle,conf_source,"source")
            conf_path = analysis_job(conf_source,"source",360106,root,"test",config,freeze)
            conf_template = checkpoint_load(conf_path,"test")
            def relabel(value,n,split):
                value = copy.deepcopy(value)
                value["pack"]["meta"].update(true_network_id=n,split=split)
                for metric in value["metrics"].values():
                    metric.update(true_network_id=n,split=split)
                for field in ("geometry","scores","stationarity","meat"):
                    for row in value[field]:
                        row.update(true_network_id=n,split=split)
                return value
            development = [relabel(template,n,"development") for n in config["development_network_ids"]]
            confirmation = [relabel(conf_template,n,"confirmation") for n in config["confirmation_network_ids"]]
            pilot = [{"method":BASE,"reference":ref,**geometry_difference(np.eye(5),np.eye(5)),
                      **{f"pilot_R_{a}_{b}":float(a==b) for a in range(1,6) for b in range(1,6)}}
                      for ref in ("raw_ddof1","shrunk_ddof1")]
            finish(root,config,"test",development,confirmation,freeze,pilot,[{"pass":True}],
                   [{"status":"test_skipped"}],[],None,[],[],{})
            self.assertEqual(len(list((root/"plots").glob("*.png"))),24)
            self.assertTrue((root/"decision_summary.csv").exists())
            self.assertTrue((root/"mechanism_summary.csv").exists())


if __name__ == "__main__":
    unittest.main()
