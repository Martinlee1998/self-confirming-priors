"""CPU tests of the single-edge schedule, accounting and recipient resampling."""
from copy import deepcopy
from itertools import product
import unittest

import numpy as np

from reduce_edge import (ARMS, DONORS, FIRST, FITS, FP, N_MAPS, PLANT, STAGE,
                         STREAMS, WOOD, checker, graph_digests, rankings, rank_at, summarize)


NAMES = [PLANT, WOOD] + [f'g{i}' for i in range(20)]


def config(d):
    n = len(NAMES)
    reset = dict(alpha=[1]*(n*n),beta=[2]*(n*n))
    graphs = {}
    for s in STREAMS:
        learned = deepcopy(reset)
        if (d,s) != (DONORS[-1],3):
            learned['alpha'][1] = 3  # Plant blocks wood.
        learned['alpha'][2*n+3] = 3  # g0 blocks g1.
        graphs[str(s)] = {'E': learned,'R': reset}
    return dict(fit=d,targets=NAMES,graphs=graphs)


def synthetic():
    rows = []
    for i,d,s in product(range(8),DONORS,STREAMS):
        gate = int((d,s)!=(DONORS[-1],3))
        base = 3 + DONORS.index(d)
        single = gate*(i+1)
        levels = dict(R=base,W=base+single,O=base+1,
                      E=base+single+1+.5*gate,A=base+single+3+.5*gate)
        for a in ARMS:
            count = int(N_MAPS*levels[a])
            plant = 16 + 32*gate*int(a in 'WEA')
            row = dict(fit=FITS[i],donor=d,stream=s,stage=STAGE,arm=a,n=N_MAPS,
                       gate_added=gate,coverage_sum=count,second_available=60,second_plant=plant)
            row['hits_'+PLANT] = plant
            for j,t in enumerate(NAMES[1:]):
                row['hits_'+t] = min(max(count-plant-j*N_MAPS,0),N_MAPS)
            rows.append(row)
    return rows


class EdgeTest(unittest.TestCase):
    def test_graph_pin(self):
        lf = graph_digests(b'{"a":1}\n')
        self.assertEqual(lf, graph_digests(b'{"a":1}\r\n'))
        self.assertTrue(lf.isdisjoint(graph_digests(b'{"a":2}\n')))
        with self.assertRaises(AssertionError):
            graph_digests(b'{"a":1}\n\n')

    @classmethod
    def setUpClass(cls):
        cls.data = synthetic()
        cls.result = summarize(cls.data)

    def test_rank_schedule(self):
        expected = {'R':'RRR','W':'RWR','O':'ROR','E':'RER','A':'EEE'}
        for a in ARMS:
            self.assertEqual(''.join(rank_at(a,q) for q in (1,2,3)),expected[a])
        g = rankings(config(DONORS[0]),0)
        for a in ('R','W','O','E'):
            self.assertEqual(PLANT in g[a][0][WOOD],a in 'WE')
            self.assertEqual('g0' in g[a][0]['g1'],a in 'OE')
        unchanged = rankings(config(DONORS[-1]),3)
        self.assertEqual(unchanged['W'],unchanged['R'])
        self.assertEqual(unchanged['O'],unchanged['E'])

    def test_reconstruct_choices_and_stop_after_first(self):
        c = {d:config(d) for d in DONORS}
        check, _ = checker(c)
        donor = DONORS[0]
        g = c[donor]['graphs']['0']['E']
        draws = np.random.default_rng([FIRST,0,0,41101999]).random(2)
        roots = [name for name in NAMES if name not in (WOOD,'g1')]
        mask = dict.fromkeys(NAMES,False)
        scores = dict.fromkeys(roots,0)
        steps = [dict(start_step=i*192,end_step=(i+1)*192,probe=None,candidates=[],
                      mask=mask,ordinary_support=roots,target_uniform=u,target_hit=False,
                      fallback=False,eligible_max=roots,new_unlocks=scores,
                      target=roots[int(u*len(roots))],ranking_graph='R')
                 for i,u in enumerate(draws)]
        steps[1].update(ranking_graph='W',eligible_max=[PLANT],target=PLANT,
                        new_unlocks={**scores,PLANT:1})
        r = dict(stream=0,ordinal=1,phase='evaluation',graph_start=g,graph_end=g,
                 paired_commits=[],witnesses=[],ES_pair_credits=[],native_steps=384,
                 actions=[0]*384,first_hit_steps={},coverage=0,decisions=steps,
                 arm='W',**{key:'shared' for key in FP})
        check(donor,r)
        check(donor,dict(r,decisions=steps[:1],native_steps=192,actions=[0]*192))
        for patch in [dict(ranking_graph='O'),dict(eligible_max=roots),
                      dict(new_unlocks=scores),dict(target=WOOD),dict(target_uniform=.2)]:
            with self.assertRaises(AssertionError):
                check(donor,dict(r,decisions=[steps[0],{**steps[1],**patch}]))
        with self.assertRaises(AssertionError):
            check(donor,dict(r,graph_end=c[donor]['graphs']['0']['R']))

    def test_counts(self):
        self.assertEqual(self.result['episodes'],40960)
        c = self.result['counts']['W']
        self.assertEqual(c['n'],8192)
        self.assertEqual(c['second_available'],8*16*60)
        self.assertEqual(c['second_plant'],8*(15*48+16))
        self.assertEqual(c['hits'][PLANT],c['second_plant'])
        self.assertEqual(c['coverage_sum'],sum(c['hits'].values()))
        self.assertEqual(self.result['coverage']['R']['mean'],4.5)

    def test_paired_contrasts(self):
        delta = 4.5*15/16
        interaction = .5*15/16
        expected = {'W-R':delta,'O-R':1.,'E-O':delta+interaction,
                    'E-W':1.+interaction,'interaction':interaction,
                    'E-R':1.+delta+interaction,'A-R':3.+delta+interaction,'A-E':2.}
        self.assertEqual({k:v['mean'] for k,v in self.result['effects'].items()},expected)
        x = self.result['excluding_planting']['effects']['W-R']
        self.assertEqual(x['mean'],delta-.5*15/16)
        self.assertEqual(self.result['effects']['O-R']['interval'],[1.,1.])

    def test_resampling_unit(self):
        effect = self.result['effects']['W-R']
        expected = np.arange(1,9)*15/16
        draws = np.random.default_rng(20270102).choice(expected,(100000,8),replace=True)
        limits = np.percentile(draws.mean(axis=1),[2.5,97.5]).tolist()
        self.assertEqual(effect['by_fit'],dict(zip(FITS,expected)))
        self.assertEqual(effect['interval'],limits)
        self.assertEqual(effect['by_donor'][DONORS[-1]],4.5*.75)

    def test_bad_panel(self):
        c = self.data
        for bad in (c[:-1],c+c[:1],c[1:]+c[1:2],
                    c[:-1]+[dict(c[-1],n=63)],c[:-1]+[dict(c[-1],coverage_sum=1)]):
            with self.assertRaises(AssertionError):
                summarize(bad)


if __name__ == '__main__':
    unittest.main()
