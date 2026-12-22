from src.utils.brdg38_environment import configure
configure()
import inspect
import tempfile
from pathlib import Path
import unittest
import numpy as np
from src.ssm.brdg38_posterior import smooth_parameters,frozen_moments
from src.ssm.trfb38_basis import gaussian_basis,reconstruct_B,trf_features,trf_drive
from src.ssm.restart38_kalman import drive_smoother
from src.ssm.bq38_moments import posterior_moments
from src.utils.brdg38_io import posterior_unit


def fixture(m=2):
    rng=np.random.default_rng(3885101); T=70
    A=np.zeros((5,m,m)); A[0]=.3*np.eye(m); A[0,0,1]=.05; A[1]=-.05*np.eye(m)
    Theta=rng.normal(size=(m,1,4))*.1; B=reconstruct_B(Theta,gaussian_basis())
    u=rng.normal(size=(T,1)); history=rng.normal(size=(20,1)); C=rng.normal(size=(2*m,m))
    Q=.5*np.eye(m); R=.6*np.eye(2*m)
    phi=trf_features(np.vstack((history,u)),gaussian_basis())[-T:]
    drive=trf_drive(Theta,phi); x=np.zeros((T,m))
    for t in range(T):
        x[t]=drive[t]+rng.normal(size=m)*np.sqrt(.5)
        for k in range(1,min(5,t)+1):
            x[t]+=A[k-1]@x[t-k]
    y=x@C.T+rng.multivariate_normal(np.zeros(2*m),R,T)
    mask=np.zeros((m,m),bool); mask[0,1]=True
    data=dict(A=A,Theta_true=Theta,B=B,Q=Q,R=R,C=C,u=u,y=y,x=x,mask=mask,input_prehistory=history)
    cfg=dict(solver='BLOCK_FILTER_STRUCTURED_RTS',posterior_PSD_relative_tolerance=1e-10,
        maximum_iterations=50,kernel_matrix=np.eye(5),n_frequencies=128)
    return data,cfg


class BridgePosteriorTests(unittest.TestCase):
    def test_true_state_not_in_smoother_signature_and_dense_reference(self):
        data,cfg=fixture()
        self.assertNotIn('x',inspect.signature(smooth_parameters).parameters)
        value=smooth_parameters(data['y'],data['u'],data['input_prehistory'],data['A'],data['Theta_true'],data['B'],data['Q'],data['C'],data['R'],cfg)
        phi=value['arrays']['phi']
        raw=drive_smoother(data['y'],trf_drive(data['Theta_true'],phi),data['A'],data['C'],data['Q'],data['R'],solver='DENSE_HISTORICAL',full=True)
        reference=posterior_moments(raw,phi,1,2)
        actual=frozen_moments(value)
        for key in reference:
            np.testing.assert_allclose(actual[key],reference[key],rtol=1e-9,atol=1e-10)
        np.testing.assert_allclose(value['arrays']['state_mean'],raw['smoother']['x_smooth'][:,:2],rtol=1e-9,atol=1e-10)
        for k in range(5):
            np.testing.assert_allclose(value['arrays']['cross_covariances_1to5'][:,k],raw['smoother']['P_lag_one'][:,:2,k*2:(k+1)*2],rtol=1e-9,atol=1e-10)
        self.assertFalse(value['info']['true_states_supplied_to_smoother'])

    def test_compressed_roundtrip_and_configuration_validation(self):
        data,cfg=fixture()
        value=smooth_parameters(data['y'],data['u'],data['input_prehistory'],data['A'],data['Theta_true'],data['B'],data['Q'],data['C'],data['R'],cfg)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            posterior_unit(root,'fixture','TP',lambda:value)
            restored=posterior_unit(root,'fixture','TP')
            for key in value['arrays']:
                np.testing.assert_array_equal(restored['arrays'][key],value['arrays'][key])
            with self.assertRaises(ValueError):
                posterior_unit(root,'changed','TP')


if __name__=='__main__':
    unittest.main()
