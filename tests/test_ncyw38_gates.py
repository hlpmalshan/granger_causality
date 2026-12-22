from src.utils.ncyw38_environment import configure
configure()
import copy
import tempfile
from pathlib import Path
import unittest
from src.stats.ncyw38_support import ALL_METHODS,ALIASES,NC,NAIVE,ORACLE,HOYW,IND,HARD
from src.stats.ncyw38_gates import development_gate,confirmation_gate
from src.stats.ncyw38_workflow import candidate_manifest,Study

LIMITS=dict(missed_rank_gain_over_IND=2.,min_network_recall_loss=.03,escape2_rescue=.30,strong_escape2_rescue=.50)


def fixture(scope='DEV',correction=True,total=20,hard_tp=18,nc_tp=19):
    # Minimal edge/count fixture for gate arithmetic, not a fitted network.
    values=[]; nets=(370100,370101,370102) if scope=='DEV' else (370106,370107,370108)
    for rho in (0.,.95):
        for n in nets:
            for replicate in range(3):
                meta=dict(scope=scope,network_seed=n,replicate=replicate,rho_u=rho)
                fits={}; support=[]; edges=[]
                for method in ALL_METHODS:
                    tp=nc_tp if method==NC else total if method==ORACLE else hard_tp
                    fits[method]=dict(row=dict(meta,method=method,A_active_RMSE=.1 if method==NC else .2,
                        A_zero_RMSE=.2 if method==NC else .1,A_norm_AUPRC=.65 if method==NC and correction else .5))
                    support.append(dict(meta,method=method,support_valid=True,active_total=total,active_retained=tp,selected_offdiag=50))
                for source in (1,2):
                    e=dict(meta,target=0,source=source,true_active=True,selected_38f=False,true_group_norm=1.,K_i=10,NC_escape2=source==1)
                    for method in ALL_METHODS:
                        alias=ALIASES[method]; error=.4 if method==NC and correction else .9 if method==IND else 1.
                        e[alias+'_error']=error; e[alias+'_rank']=4. if method==NC else 10. if method==NAIVE else 17.
                        e[alias+'_group_norm']=.6; e['selected_'+alias+'_fixedK']=source==1
                    edges.append(e)
                values.append(dict(meta=meta,fits=fits,support=support,edges=edges,numerically_valid=True,
                    completed=True,escape=dict(n_missed=2,n_missed_captured=1)))
    return values


class GateTests(unittest.TestCase):
    def test_exact_count_threshold_and_correction_value_requirement(self):
        v=fixture(total=50,hard_tp=45,nc_tp=46)
        for case in v:
            for edge in case['edges']:
                edge['NC_escape2']=False
        gate=development_gate(v)
        self.assertTrue(gate['checks']['pooled_recall_gain'])
        self.assertTrue(gate['INDEPENDENT_EDGE_SIGNAL_PRESENT'])
        bad=fixture(correction=False)
        self.assertFalse(development_gate(bad)['INDEPENDENT_EDGE_SIGNAL_PRESENT'])

    def test_confirmation_requires_both_rhos_and_bounded_network_loss(self):
        v=fixture('CONF'); cfg=dict(confirmation_limits=LIMITS)
        self.assertTrue(confirmation_gate(v,cfg)['passed'])
        bad=copy.deepcopy(v)
        for case in bad:
            if case['meta']['rho_u']==.95:
                for e in case['edges']:
                    e['NC_rank']=18.
        self.assertFalse(confirmation_gate(bad,cfg)['passed'])

    def test_truth_labels_cannot_change_production_profile_candidate_membership(self):
        v=fixture(); subset=[v[0]]; first=candidate_manifest(subset,[])
        altered=copy.deepcopy(subset)
        for e in altered[0]['edges']:
            e['true_active']=not e['true_active']
        second=candidate_manifest(altered,[])
        ids=lambda rows:[(r['target'],r['source'],r['candidate_role']) for r in rows]
        self.assertEqual(ids(first),ids(second))
        self.assertTrue(all(r['is_truth_free_candidate'] for r in first))

    def test_closed_signal_gate_and_weak_geometry_do_not_skip_cheap_confirmation(self):
        class Dummy(Study):
            def cases_batch(self,scope):
                self.scopes.append(scope); values=fixture(scope,correction=False)
                for case in values:
                    case['fits'][NC]['row']['CORRECTED_GRAM_GEOMETRY_WEAK']=True
                return values
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); study=Dummy(root,{},'fixed',None,None); study.scopes=[]
            self.assertEqual(study.run(),'COMPLETED')
            self.assertEqual(study.scopes,['DEV','CONF'])
            self.assertTrue((root/'confirmation_opened.json').exists())
            self.assertFalse((root/'profile_candidate_manifest.csv').exists())


if __name__=='__main__':
    unittest.main()
