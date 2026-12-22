import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from test_dntk38_pipeline import controlled
from src.stats.priority38m_fits import run_fit, job, fit_name
from src.stats.priority38m_state import preserved, execution_config, SNAPSHOT
from src.stats.plik38_profiles import run_profile
from src.stats.plik38_support import unit
from src.stats.gp_moment_meg_support import file_hash
from src.utils.qshrink38_io import atomic_json, unit as write_unit
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.utils.plik38_environment import native_path, configure


class ResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure()
        cls.data,*_=controlled()
        cls.ind=dict(A=cls.data['A']*.8,Theta=cls.data['Theta_true']*.8,Q=cls.data['Q']*1.1)
        target,source=next((i,j) for i,j in np.argwhere(np.linalg.norm(cls.data['A'],axis=0)>0) if i!=j)
        cls.item=dict(network_seed=370100,replicate=0,rho_u=0.,target=int(target),source=int(source),edge_kind='MISSED')

    def test_interrupted_priority_fit_resumes_same_accepted_state(self):
        name,spec=job(self.item,1.,'S0_IND')
        cfg=dict(profile_max_iterations=3)
        with tempfile.TemporaryDirectory() as tmp:
            root=native_path(tmp)
            with patch('src.stats.priority38m_fits.context',return_value=(self.data,dict(param=self.ind,converged=True))):
                def stop(message):
                    if 'EM 2/' in message:
                        raise RuntimeError('safe test interruption')
                with self.assertRaisesRegex(RuntimeError,'safe test interruption'):
                    run_fit(root,'same',spec,cfg,progress=stop)
                path=root/'checkpoints'/name/'model.pkl'
                state=load_model(path,'same')
                self.assertEqual(len(state.history_),1)
                resumed=run_fit(root,'same',spec,cfg)
                direct=run_fit(root/'direct','same',spec,cfg)
                for k in ('A','Theta','Q'):
                    np.testing.assert_allclose(resumed['result']['param'][k],direct['result']['param'][k],rtol=0,atol=1e-12)
                self.assertEqual(resumed['row']['n_iterations'],3)
                self.assertFalse(resumed['row']['converged'])
                with self.assertRaisesRegex(ValueError,'identity changed'):
                    run_fit(root,'same',spec,dict(profile_max_iterations=4))

    def test_priority_and_original_full_profile_share_fit_identifiers_and_identity(self):
        name,spec=job(self.item,0.,'S0_IND')
        with tempfile.TemporaryDirectory() as tmp:
            root=native_path(tmp)
            with patch('src.stats.priority38m_fits.context',return_value=(self.data,dict(param=self.ind,converged=True))):
                saved=run_fit(root,'same',spec,dict(profile_max_iterations=1))
            write_unit(root,'same',name,lambda:saved)
            source=root/'artifacts'/(name+'.pkl'); sha=file_hash(source)
            state=load_model(root/'checkpoints'/name/'model.pkl','same')
            self.assertEqual(state.identity['source'],'IND')
            self.assertEqual(state.identity['level'],3)
            # Existing full-profile at() must read the priority artifact without
            # optimizing that alpha/start again. All other starts are stubbed.
            def cached(root_,digest,name_,calculate=None):
                if name_==name:
                    return unit(root_,digest,name_)
                value=copy.deepcopy(saved);value['row']['converged']=False
                return value
            with (patch('src.stats.plik38_profiles.context',return_value=(self.data,dict(param=self.ind,converged=True))),
                  patch('src.stats.plik38_profiles.unit',side_effect=cached),
                  patch('src.stats.plik38_profiles.optimize',side_effect=AssertionError('completed fit recomputed'))):
                profile=run_profile(root,'same',self.item,1000,3,'PRIMARY',dict(local_refinement=False))
            self.assertEqual(profile['results'][(0.,'S0_IND')],name)
            self.assertEqual(file_hash(source),sha)

    def test_numerical_config_and_original_outputs_are_immutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=native_path(tmp); archive=root/'archive'; archive.mkdir()
            cfg=dict(tolerance=1e-7,implementation_hashes={},dependency_hashes={})
            atomic_json(cfg,root/'experiment_config.json')
            write_unit(root,configuration_digest(cfg),'old',lambda:dict(completed=True))
            artifact=root/'artifacts/old.pkl'; sidecar=artifact.with_suffix('.sha256.json')
            record=dict(archive=str(archive),numerical_digest=configuration_digest(cfg),
                        original_config_SHA256=file_hash(root/'experiment_config.json'),
                        artifacts={'old':dict(SHA256=file_hash(artifact),sidecar_SHA256=file_hash(sidecar))},checkpoints={})
            atomic_json(record,root/SNAPSHOT)
            runtime,digest,execution_digest=execution_config(root)
            self.assertEqual(digest,configuration_digest(cfg));self.assertEqual(runtime['tolerance'],1e-7)
            self.assertNotEqual(digest,execution_digest)
            atomic_json(dict(cfg,tolerance=1e-6),root/'experiment_config.json')
            with self.assertRaisesRegex(ValueError,'numerical configuration changed'):
                preserved(root)
            atomic_json(cfg,root/'experiment_config.json')
            artifact.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'completed output changed'):
                preserved(root)


if __name__=='__main__':
    unittest.main()
