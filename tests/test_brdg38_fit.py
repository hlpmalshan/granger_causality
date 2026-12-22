from src.utils.brdg38_environment import configure
configure()
import tempfile
from pathlib import Path
import json
import unittest
from unittest.mock import patch
import numpy as np
from test_brdg38_posterior import fixture
from src.stats.brdg38_fit import fit_fixed
from src.stats.brdg38_support import PARENT
from src.ssm.trfb38_model import make_model
from src.ssm.trfb38_basis import gaussian_basis,trf_features
from src.ssm.trfb38_joint_mstep import observed_moments
from src.utils.opt38_monitor import OptimizationMonitor
from src.utils.gp_nonvar_model_checkpoint import save_model,load_model


class BridgeFixedFitTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name); self.monitor=OptimizationMonitor(self.root/'off',enabled=False)
        self.rule=json.loads((PARENT/'frozen_screen_rule.json').read_text())
        self.data,self.cfg=fixture(10)

    def test_observed_and_zero_covariance_moments_identical_without_E_steps(self):
        phi=trf_features(np.vstack((self.data['input_prehistory'],self.data['u'])),gaussian_basis())[-len(self.data['u']):]
        moments=observed_moments(self.data['x'],phi)
        model=make_model(self.data,'IND-DENSE',self.cfg,'Q_FIX_010',self.monitor)
        model.initialize_regression(); model.A_mean_matrices_=model._unpack_A(model._beta_means_)
        model.n_iter_=0; model.fit_wall_seconds_=model.fit_CPU_seconds_=0.
        with patch.object(model,'smooth',side_effect=AssertionError('E-step forbidden')):
            fixed,_=fit_fixed(self.data,self.data['x'],self.cfg,self.rule,self.monitor,moments= moments,model=model)
        observed,_=fit_fixed(self.data,self.data['x'],self.cfg,self.rule,self.monitor)
        for key in ('A','B','Theta','Q','alpha'):
            np.testing.assert_array_equal(fixed[key],observed[key])
        self.assertEqual(fixed['E_steps_in_refit'],0)

    def test_interrupted_fixed_fit_resumes_bitwise(self):
        full,_=fit_fixed(self.data,self.data['x'],self.cfg,self.rule,self.monitor)
        def interrupt(model):
            if model.n_iter_==3:
                save_model(model,self.root/'fit.pkl','fixture')
                raise RuntimeError('fixture interruption')
        with self.assertRaisesRegex(RuntimeError,'fixture interruption'):
            fit_fixed(self.data,self.data['x'],self.cfg,self.rule,self.monitor,checkpoint=interrupt)
        model=load_model(self.root/'fit.pkl','fixture')
        resumed,_=fit_fixed(self.data,self.data['x'],self.cfg,self.rule,self.monitor,model=model)
        for key in ('A','B','Theta','Q','alpha'):
            np.testing.assert_array_equal(full[key],resumed[key])


if __name__=='__main__':
    unittest.main()
