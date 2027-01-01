"""CPU-only checks for the two selectors and archived pre-state replay."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from zipfile import ZipFile

from run_timing import (BC, PPO, RULES, STREAMS, Reference, active, budget_choice,
                        check_replay, variants)
from reduce_timing import summarize_panel, summarize_fork


class Provider:
    def __init__(self):
        self.graph = self
        self.order = [0, 2, 1, 3, 4]

    def probability(self, i, j):
        return .9 if self.order.index(i) < self.order.index(j) else .1

    def distribution(self, achieved, _):
        unfinished = [i for i in self.order if not achieved['ABCDE'[i]]]
        return [float(bool(unfinished) and i == unfinished[0]) for i in range(5)]

    def select(self, achieved, _, u):
        dist = self.distribution(achieved, 0)
        return 'ABCDE'[dist.index(1.)] if 1. in dist else None


def select(name, hits='', q=0, used=(), masks=(), history=None, world=1):
    status = {a: a in hits for a in 'ABCDE'}
    return budget_choice(Provider(), status, name, history or {}, world,
                         set(masks), set(used), q, .121, .807)


class TimingTests(unittest.TestCase):
    def test_initial(self):
        target, choice, _ = select('ES_one')
        self.assertEqual((target, choice['pair_key']), ('C', 'A|C'))
        self.assertEqual(select('ES'), select('ES_one'))
        for n in ('G', 'G_one', 'Delay2_one', 'Delay3_one'):
            self.assertEqual(select(n)[:2], ('A', None))

    def test_cap_after_challenge(self):
        target, choice, _ = select('G_one', 'A', 1)
        self.assertEqual((target, choice['pair_key']), ('B', 'B|C'))
        args = ('AB', 2, ['B|C'], ['10000'])
        target, choice, _ = select('G', *args)
        self.assertEqual((target, choice['pair_key']), ('D', 'C|D'))
        target, choice, audit = select('G_one', *args)
        self.assertEqual((target, choice, audit['reason']), ('C', None, 'cap_one'))
        self.assertEqual(audit['ordinary_u'], .121)
        self.assertEqual(audit['challenge_u'], .807)

    def test_suspension(self):
        hist = {'A|C': {'cooldown_until_world':6}}
        for world in (4,5,6):
            self.assertEqual(select('ES_one', history=hist, world=world)[:2], ('A', None))
            self.assertIsNotNone(select('ES_one', 'A', 1, history=hist, world=world)[1])
        self.assertEqual(select('ES_one', history=hist, world=7)[0], 'C')
        paused = {'B|C': {'cooldown_until_world':6}}
        self.assertEqual(select('G_one', 'A', 1, history=paused, world=6)[:2], ('C',None))

    def test_schedule(self):
        self.assertEqual(sum(len(variants(p))*len(STREAMS) for p in RULES), 32)
        self.assertNotIn('Delay2_one', variants('P2'))
        self.assertIn('Delay2_one', variants('CD'))
        self.assertIn('Delay3_one', variants('DE'))
        for taps in (2, 3):
            name = f'Delay{taps}_one'
            for n in range(taps):
                self.assertEqual(select(name, 'A', n)[:2], ('C', None))
            self.assertEqual(select(name, 'A', taps)[0], 'B')

    def test_weight_histories_within_streams(self):
        # Only the shorter stream has an effect. Pooling worlds would halve it.
        cells = {}
        for a in PPO:
            for s in STREAMS:
                c = {prefix + key: int(s == 301 and prefix == 'G_')
                     for key in ('order','focal','first_hit') for prefix in ('G_','ES_')}
                cells[a,s] = [c]*(8 if s == 301 else 24)
        results = summarize_fork(cells)
        self.assertEqual(results['active']['ordinary_first_minus_control']['order']['by_fit'], [.5]*4)

    def test_family_and_interaction(self):
        # Each family must be reducible without the other. One extra goal in
        # the delayed, capped arm of one stream contributes 0.1 to mean R.
        for fits in (BC, PPO):
            cells = {}
            for fit in fits:
                for p in RULES:
                    for s in STREAMS:
                        cells[p,fit,s] = {}
                        for a in variants(p):
                            d = int(s == 301 and a == 'G_one')
                            stats = dict(full=0,partial=0,order=0,focal=0,focal_direct=0,R=d/5)
                            cells[p,fit,s][a] = stats,[d]*100
            summary = summarize_panel(cells,fits)
            for p in RULES:
                self.assertEqual(summary[p]['contrasts']['interaction']['R']['by_fit'], [.1]*4)
                self.assertEqual(summary[p]['contrasts']['G-ES']['R']['delta'], 0)


def test_reference(path, actors):
    with ZipFile(path) as z:
        for actor in actors:
            source = Reference(z, actor)
            for p in RULES:
                for s in STREAMS:
                    for phase, last in [('acq',40), ('eval',100)]:
                        for index in (1, last):
                            _, row = source.fetch(p, s, phase, index)
                            check_replay(deepcopy(row), row, RULES[p])
                            other = deepcopy(row)
                            other['arms']['ES']['actions'][0] = -1
                            with unittest.TestCase().assertRaises(AssertionError):
                                check_replay(other, row, RULES[p])
                    for index in range(1,9):
                        _, row = source.fetch('P2', s, 'acq', index)
                        assert active(row['before']['ES'])
        print('Reference checks passed:', actors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--five', type=Path, required=True)
    parser.add_argument('--ppo-records', type=Path)
    parser.add_argument('--bc-records', type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O')
    sys.path.insert(0, str(args.five.resolve(strict=True)))
    if args.ppo_records:
        test_reference(args.ppo_records, PPO)
    if args.bc_records:
        test_reference(args.bc_records, BC)
    unittest.main(argv=[sys.argv[0]])
