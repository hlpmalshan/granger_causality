import unittest
import numpy as np
from src.stats.pblk38_attribution import *


class AttributionTests(unittest.TestCase):
    def test_exact_shapley_with_interaction_efficiency_and_negative_share(self):
        values={regime(s):1-(sum({'A':1,'B':2,'Q':-1}[b] for b in s)+(4 if {'A','B'}<=set(s) else 0))
            for n in range(4) for s in itertools.combinations(BLOCKS,n)}
        a=attribution(values,'A_norm_AUPRC')
        self.assertAlmostEqual(a['phi']['A'],3); self.assertAlmostEqual(a['phi']['B'],4)
        self.assertAlmostEqual(a['phi']['Q'],-1); self.assertAlmostEqual(sum(a['phi'].values()),6)
        self.assertLess(a['shares']['Q'],0)
        self.assertAlmostEqual(a['degradation']['III'],1)

    def test_standard_orthogonal_factorial_effect_and_coefficient(self):
        values={regime(s):2*np.prod([1 if b in s else -1 for b in 'AB']) for n in range(4) for s in itertools.combinations(BLOCKS,n)}
        a=attribution(values,'A_norm_AUPRC')
        self.assertAlmostEqual(a['effects']['AB']['effect'],4)
        self.assertAlmostEqual(a['effects']['AB']['coefficient'],2)
        self.assertAlmostEqual(a['effects']['A']['effect'],0)
        self.assertFalse(a['normalization_valid'])

    def test_reversed_or_negligible_degradation_cannot_establish_dominance(self):
        values={regime(s):len(s) for n in range(4) for s in itertools.combinations(BLOCKS,n)}
        a=attribution(values,'A_norm_AUPRC'); self.assertFalse(a['positive_degradation'])
        self.assertEqual(phase_a_decision({m:a for m in EDGE_METRICS})['primary_diagnosis'],'NO_PARAMETER_BLOCK_EXPLAINS_DEGRADATION')
        a=attribution({r:1 for r in values},'A_norm_AUPRC'); self.assertTrue(np.isnan(a['shares']['A']))

    def test_dominance_and_phaseB_gate_are_metric_specific(self):
        result={}
        for m in METRICS:
            loss={regime(s):sum({'A':.6,'B':.25,'Q':.15}[b] for b in s) for n in range(4) for s in itertools.combinations(BLOCKS,n)}
            values=loss if m in LOWER else {r:1-v for r,v in loss.items()}
            result[m]=attribution(values,m)
        d=phase_a_decision(result)
        self.assertEqual(d['primary_diagnosis'],'A_POSTERIOR_FEEDBACK_DOMINANT'); self.assertTrue(d['PHASE_B_OPENED'])
        self.assertFalse(phase_a_decision(result,False)['PHASE_B_OPENED'])

    def test_cross_moment_diagnosis_requires_four_consistent_metrics(self):
        baseline={}; decomposed={k:{} for k in ('D1','D2','D3')}
        for m in EDGE_METRICS:
            vals={regime(s):len(s)/3 if m in LOWER else 1-len(s)/3 for n in range(4) for s in itertools.combinations(BLOCKS,n)}
            baseline[m]=dict(attribution(vals,m),truth_value=vals['TTT'])
            for k,d in [('D1',.9),('D2',.1),('D3',1.)]:
                decomposed[k][m]=d if m in LOWER else 1-d
        self.assertEqual(moment_decision(decomposed,baseline),'POSTERIOR_CROSS_MOMENT_DEGRADATION_DOMINANT')


if __name__=='__main__':
    unittest.main()
