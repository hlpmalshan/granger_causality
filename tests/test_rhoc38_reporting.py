import unittest
from src.stats.rhoc38_reporting import paired_tables, group_summary, diagnosis, METRICS


def records():
    result = []
    for n in (370106, 370107, 370108):
        for rep in range(3):
            for rho in (0., .5, .8, .95):
                for branch in ('ORACLE', 'LATENT'):
                    row = {key:1. for key in METRICS}
                    row.update(network_seed=n, replicate=rep, data_seed=n+rep, rho_u=rho, branch=branch,
                        converged=True, canonical_corr_true_median=.7 if rho == 0 else .98,
                        canonical_corr_posterior_median=.72 if rho == 0 else .99,
                        condition_number_median=10. if rho == 0 else 100.,
                        A_self_RMSE=.01 if branch == 'ORACLE' else .03,
                        B_RMSE=.01 if branch == 'ORACLE' else .03,
                        H_u_NRMSE=.01 if branch == 'ORACLE' else .03,
                        GC_AUPRC=.9 if branch == 'ORACLE' else .6)
                    result.append(row)
    return result


class PersistenceReportingTests(unittest.TestCase):
    def test_pairs_and_gap_signs_are_matched_by_dataset(self):
        gaps, contrasts = paired_tables(records())
        self.assertEqual(len(gaps), 36)
        self.assertEqual(len(contrasts), 54)
        self.assertAlmostEqual(gaps[0]['oracle_latent_gap_A_self'], .02)
        self.assertAlmostEqual(gaps[0]['oracle_latent_gap_GC_AUPRC'], .3)
        self.assertTrue(all(r['reference_rho'] == .95 for r in contrasts))
        groups = group_summary(records())
        self.assertEqual(len(groups), 8)
        self.assertTrue(all(r['n_total'] == 9 and r['n_network_clusters'] == 3 for r in groups))

    def test_conservative_diagnosis_patterns_and_incomplete_data(self):
        config = dict(primary_networks=[370106, 370107, 370108],
            decision_rules=dict(relative_effect=.05, absolute_AUPRC_effect=.02))
        decision = diagnosis(records(), config, True)
        self.assertEqual(decision['OVERALL_IDENTIFIABILITY_DIAGNOSIS'], 'LATENT_INFERENCE_DOMINANT')
        self.assertEqual(diagnosis(records()[:-1], config, True)['OVERALL_IDENTIFIABILITY_DIAGNOSIS'], 'INCONCLUSIVE')
        failed = records(); failed[0]['converged'] = False
        self.assertEqual(diagnosis(failed, config, True)['OVERALL_IDENTIFIABILITY_DIAGNOSIS'], 'INCONCLUSIVE')

    def test_structural_and_mixed_patterns_use_frozen_rules(self):
        config = dict(primary_networks=[370106, 370107, 370108],
            decision_rules=dict(relative_effect=.05, absolute_AUPRC_effect=.02))
        data = records()
        for row in data:
            low = row['rho_u'] == 0.
            for field in ('A_self_RMSE', 'B_RMSE', 'GC_NRMSE', 'H_u_NRMSE'):
                row[field] = .01 if low else .1
            row['GC_AUPRC'] = .9 if low else .6
        self.assertEqual(diagnosis(data, config, True)['OVERALL_IDENTIFIABILITY_DIAGNOSIS'], 'STRUCTURAL_CONFOUNDING_DOMINANT')
        for row in data:
            if row['rho_u'] == 0. and row['branch'] == 'LATENT':
                row['A_self_RMSE'] = .03
        self.assertEqual(diagnosis(data, config, True)['OVERALL_IDENTIFIABILITY_DIAGNOSIS'], 'MIXED_STRUCTURAL_AND_LATENT')


if __name__ == '__main__':
    unittest.main()
