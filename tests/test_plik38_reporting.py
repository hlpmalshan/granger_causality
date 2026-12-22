from src.utils.plik38_environment import configure
configure()
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from src.stats.plik38_support import unit,LEVELS
from src.stats.plik38_geometry import summarize,GRID
from src.stats.plik38_reporting import save_results
from src.stats.plik38_workflow import plan


class ReportingTests(unittest.TestCase):
    def test_all_profile_outputs_handle_partial_run_without_claiming_completion(self):
        missed=[dict(network_seed=370101,replicate=i%3,rho_u=.95*(i//3),target=i,source=10+i,
            edge_kind='MISSED',control_source=19,matched_missed_source=10+i) for i in range(6)]
        retained=[dict(r,edge_kind='RETAINED',source=19) for r in missed]
        panels=dict(missed=missed,retained=retained,L3=missed+retained,T=missed[:4]+retained[:4])
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); (root/'logs').mkdir()
            for item in panels['L3']:
                for level in (0,1,2,3,4):
                    points=[dict(item,T=1000,scope='PRIMARY',profile_level=LEVELS[level],alpha=a,start_label='EXACT',converged=True,
                        observed_loglik=-40*(a-(0 if level<3 and item['edge_kind']=='MISSED' else 1))**2,
                        n_iterations=0,nuisance_vector=np.zeros(2),other_target_A_change_norm=0,target_B_change_norm=0,target_Q_change=0,
                        global_A_change_norm=0,global_B_change_norm=0,global_Q_change_norm=0) for a in GRID]
                    summary=summarize(points,level==4)
                    profile=dict(completed=True,item=item,T=1000,scope='PRIMARY',level=level,points=points,summary=summary,results={},skipped_starts=[])
                    name='PROFILE_'+str(item['target'])+'_'+item['edge_kind']+'_L'+str(level)
                    for a in (0.,1.):
                        fit_name='FIT_'+name+str(a)
                        value=dict(completed=True,row=next(r for r in points if r['alpha']==a),
                            result=dict(param=dict(A=np.zeros((5,20,20)),Theta=np.zeros((20,1,4)),Q=np.eye(20)),history=[]))
                        unit(root,'controlled',fit_name,lambda:value)
                        profile['results'][a,'EXACT']=fit_name
                    unit(root,'controlled',name,lambda:profile)
            cfg=dict(closed_branches=dict(SCALE_READY=False),grid=list(GRID))
            with patch('src.stats.plik38_reporting.freeze_panels',return_value=panels):
                result=save_results(root,cfg,'controlled','RUNNING',plots=True)
            self.assertFalse(result['complete']); self.assertEqual(result['primary_L3_missed_count'],6)
            self.assertEqual(result['primary_diagnosis'],'OPTIMIZATION_OR_FIXED_POINT_LIMITATION')
            self.assertEqual(len(list((root/'plots').glob('*.png'))),17)
            self.assertEqual((root/'scientific_report.md').read_text(encoding='utf8').count('## '),40)
            self.assertTrue((root/'profile_convergence_diagnostics.csv').exists())


if __name__=='__main__':
    unittest.main()
