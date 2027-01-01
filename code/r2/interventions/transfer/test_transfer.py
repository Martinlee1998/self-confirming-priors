"""CPU-only tests: known effects on a balanced crossed design, no rollouts."""
from itertools import product
import unittest

import numpy as np

from reduce_transfer import ARMS, CELL_SIZE, DONORS, FITS, STAGES, summarize


def synthetic():
    cells = []
    for s, r, d in product(range(2), range(8), range(4)):
        base = 2 + d
        levels = dict(EE=base+1+r+s*(1.5+d/4), ER=base+.5, RE=base+1+r,
                      RR=base, EU=base+r/4, RU=base)
        for a in ARMS:
            cells.append(dict(stage=STAGES[s],fit=FITS[r],donor=DONORS[d],arm=a,
                              n=CELL_SIZE,coverage_sum=int(CELL_SIZE*levels[a]),
                              placement_hits=r+d,sapling_openings=10+r+d))
    return cells


class TransferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = summarize(synthetic())

    def test_totals_and_arms(self):
        self.assertEqual(self.result['episodes'],98304)
        p = self.result['20000']
        self.assertEqual(p['counts']['ER'],dict(n=8192,placement_hits=160,sapling_openings=480))
        self.assertEqual(p['coverage']['RR']['mean'],3.5)
        self.assertEqual(p['coverage']['EE']['mean'],9.875)
        effects = p['effects']
        expected = dict(lookahead=6.375,uniform=.875,lookahead_minus_uniform=5.5,
                        eligibility_only=.5,ranking_only=4.5,interaction=1.375,
                        eligibility_given_E_ranking=1.875,ranking_given_E_eligibility=5.875,
                        lookahead_gain_E=5.5,lookahead_gain_R=0.)
        self.assertEqual({k:v['mean'] for k,v in effects.items()},expected)

    def test_whole_recipient_intervals(self):
        e = self.result['20000']['effects']['lookahead']
        self.assertEqual(e['by_fit'],dict(zip(FITS,np.arange(8)+2.875)))
        self.assertEqual(e['by_donor'],dict(zip(DONORS,6+np.arange(4)/4)))
        # Eight independent paths, even though each path sees 16 graph pairs.
        iid = np.random.default_rng(20270101).choice(np.arange(8)+2.875,(100000,8),replace=True)
        self.assertEqual(e['interval'],np.percentile(iid.mean(axis=1),[2.5,97.5]).tolist())

    def test_stage_pairing(self):
        # A large common recipient effect cancels exactly within path.
        change = self.result['change_20000_minus_4000']['effects']
        self.assertEqual(change['lookahead']['interval'],[1.875,1.875])
        self.assertEqual(change['lookahead']['by_donor'],dict(zip(DONORS,[1.5,1.75,2.,2.25])))
        self.assertEqual(change['uniform']['interval'],[0.,0.])
        self.assertEqual(change['ranking_only']['tied'],8)

    def test_graph_heterogeneity_alone_is_not_a_fit_effect(self):
        data = synthetic()
        for row in data:
            row['coverage_sum'] = CELL_SIZE*(1 + (DONORS.index(row['donor']) if row['arm']=='EE' else 0))
        # Every donor has its own effect; averaging the frozen bank gives 1.5 for each recipient.
        e = summarize(data)['20000']['effects']['lookahead']
        self.assertEqual(list(e['by_donor'].values()),[0.,1.,2.,3.])
        self.assertEqual(e['interval'],[1.5,1.5])

    def test_no_missing_partial_or_duplicate_cells(self):
        good = synthetic()
        for bad in (good[:-1], good+[good[0]], good[:-1]+[dict(good[-1],n=255)]):
            with self.assertRaises(AssertionError):
                summarize(bad)


if __name__ == '__main__':
    unittest.main()
