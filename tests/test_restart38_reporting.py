"""The restart preserves complete scientific summaries and execution status separation."""
from src.utils.restart38_environment import configure
configure()
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
from tests.test_bq38_pipeline import paired_fixture,support_fixture
from src.stats.restart38_support import STAGES,LEGACY_STAGES,parent_configuration
from src.stats.restart38_reporting import finish,NEW_TABLES,NEW_FIGURES
from src.stats.bq38_reporting import TABLES,FIGURES
from src.stats.bq38_analysis import decide,factorial_rows
from src.utils.gp_nonvar_io import atomic_json
import pandas as pd
configure()


class ReportingTests(unittest.TestCase):
    def test_full_original_science_and_new_execution_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for folder in STAGES+LEGACY_STAGES+('plots','resources','logs','artifacts','checkpoints'):
                (root/folder).mkdir(exist_ok=True)
            frame=paired_fixture()
            evaluations=[]
            for row in frame.to_dict('records'):
                meta={key:row[key] for key in ('cell','method','network','replicate')}
                value=dict(row=row,q_hat=np.full(20,.5),attribution=[],
                    residual={**meta,'rho_off':.15,'max_abs_offdiag_correlation':.1})
                for key in ('latent','A_recovery','A_ranking','B_recovery','B_response','Q_recovery','spectral','GC_ranking'):
                    value[key]=dict(row)
                if row['cell'].endswith('QEST'):
                    value['attribution']=[{**meta,'spectral_variant':variant,'active_spectral_gc_NRMSE':.8} for variant in
                        ('production_Ahat_Qhat','A_error_only_Ahat_Qtrue','Q_error_only_Atrue_Qhat')]
                evaluations.append(value)
            fits=[{**row,'wall_seconds':10.,'CPU_seconds':9.,'peak_RAM_bytes':100000000,
                'B_update_seconds':.1,'Q_update_seconds':.05,'fit_numerical_wall_seconds':9.,'fit_numerical_CPU_seconds':8.}
                for row in frame.to_dict('records')]
            flags=decide(frame,support_fixture(),pd.DataFrame(factorial_rows(frame)))[1]
            study=SimpleNamespace(root=root,config=parent_configuration(),digest='fixture',evaluations=evaluations,
                fit_rows=fits,support_rows=support_fixture().to_dict('records'),support_stability=[dict(cell=c,support_Jaccard=.8) for c in frame.cell.unique()],
                initialization=[],status='GP_A_ROBUST_TO_ESTIMATED_BQ',reason=None,flags=flags,completed=set(),costs={},
                save=lambda:atomic_json({'status':'fixture'},root/'progress_status.json'))
            for name in ('experiment_config.json','historical_input_hashes.json','input_integrity.json','frozen_screen_rule.json','frozen_kernel.json'):
                atomic_json({'fixture':True},root/name)
            for name in ('data_manifest.csv','source_manifest.csv'):
                (root/name).write_text('fixture\nTrue\n')
            status=finish(root,study.config,'fixture',study.status,'38A_R_COMPLETED_WITH_HISTORICAL_KALMAN_RTS',study,None,'DENSE_HISTORICAL',1)
            for name in TABLES+NEW_TABLES:
                self.assertGreater((root/(name+'.csv')).stat().st_size,0)
            for name in FIGURES+NEW_FIGURES:
                self.assertGreater((root/'plots'/(name+'.png')).stat().st_size,1000)
            self.assertEqual(status['scientific_status'],'GP_A_ROBUST_TO_ESTIMATED_BQ')
            self.assertEqual(status['primary_results'],108)
            report=(root/'execution_report.md').read_text(encoding='utf8')
            self.assertIn('18. q=20 TRF readiness',report)
            self.assertIn('8. Selected Kalman/RTS solver',report)
            self.assertTrue(report.rstrip().endswith('TRF basis model.'))
            readiness=json.loads((root/'q20_TRF_readiness.json').read_text())
            self.assertEqual(readiness['additional_lag_design_bytes'],144000)
            self.assertFalse(readiness['TRF_activated'])


if __name__=='__main__':
    unittest.main()
