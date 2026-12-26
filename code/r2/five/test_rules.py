"""CPU protocol checks against the prior implementations and exhaustive masks."""
import itertools
import unittest

from fixed import m, np, setup
from selectors_r2 import TARGETS, SWAPS, choose, initial


def setUpModule():
    setup()


def graph_for(prior, name='N'):
    v = m.BASE['P1' if prior == 'P1' else 'P2'].v11
    return v.GraphState.from_json(initial(v, prior, name))


def select(arm, graph, mask='00000', *, ordinal=0, u=.01, v=.87, world=1,
           history=None, masks=(), pairs=()):
    provider = m.BASE['P2'].v11.TargetProvider(graph, mutable=False)
    achieved = dict(zip(TARGETS, map(bool, map(int, mask))))
    return choose(provider, achieved, arm, history or {}, world, set(masks),
                  set(pairs), ordinal, u, v)


class SelectorTests(unittest.TestCase):
    def test_single_swaps(self):
        for prior, ab in SWAPS.items():
            for arm in ('F', 'O', 'S', 'N', 'ES'):
                graph = graph_for(prior, arm)
                for i, j in itertools.permutations(range(5), 2):
                    active = i < j
                    if arm != 'O' and set((TARGETS[i], TARGETS[j])) == set(ab):
                        active = not active
                    self.assertEqual(graph.probability(i, j), .5 if arm == 'S' else .9 if active else .1)

    def test_delays_count_queries_not_masks(self):
        g = graph_for('P2')
        for arm, delay in [('ES', 0), ('G', 1), ('Delay2', 2), ('Delay3', 3)]:
            for ordinal in range(delay):
                t, c, audit = select(arm, g, ordinal=ordinal)
                self.assertEqual((t, c, audit['reason']), ('A', None, 'delay'))
            self.assertEqual(select(arm, g, ordinal=delay)[0], 'C')
        self.assertEqual(select('G', g, '10000', ordinal=1)[0], 'B')

    def test_cooldown_and_retirement(self):
        g = graph_for('P2')
        h = {'A|C': {'cooldown_until_world': 6}}
        for world in (4, 5, 6):
            self.assertIsNone(select('ES', g, history=h, world=world)[1])
        self.assertEqual(select('ES', g, history=h, world=7)[0], 'C')
        for kw in (dict(history={'A|C': {'retired': True}}), dict(masks=['00000']),
                   dict(pairs=['A|C']), dict(pairs=['A|B', 'C|D', 'B|E'])):
            self.assertIsNone(select('ES', g, **kw)[1])

    def test_zero_impact_and_skip(self):
        g = graph_for('P2')
        old = g.to_json()
        hist = {'A|C': {'retired': True}}
        self.assertEqual(select('ES', g, history=hist)[2]['reason'], 'empty')
        t, c, info = select('WideDI', g, history=hist)
        self.assertEqual((c['decision_impact'], info['tied']), (0, 3))
        self.assertEqual(t, select('WideRandom', g, history=hist)[0])
        t, c, info = select('WideSkip', g, history=hist)
        self.assertEqual((t, c, info['reason']), ('A', None, 'all_zero'))
        self.assertEqual(g.to_json(), old)

    def test_cycle_when_no_unblocked_target(self):
        g = graph_for('P2')
        # A and B both blocked; removing A->B changes fallback {A} to {B}.
        g.alpha[5], g.beta[5] = 6., 4.
        t, c, info = select('ES', g, mask='00111')
        self.assertEqual((t, c['decision_impact'], info['n_unblocked']), ('B', 1., 0))

    def test_three_cycle_scores_differ(self):
        g = graph_for('P2', 'S')
        for a, b, count in [(0, 1, 6), (1, 2, 7), (2, 0, 8)]:
            g.alpha[5*a+b], g.beta[5*a+b] = count, 10-count
            g.alpha[5*b+a], g.beta[5*b+a] = 10-count, count
        t, _, info = select('ES', g, mask='00011')
        scores = {probe: tv for probe, _, _, tv, _ in info['candidates']}
        self.assertEqual((t, info['n_unblocked'], scores), ('A', 0, {'A':1., 'C':.5}))

    def test_ordinal_key_and_tied_impact(self):
        g = graph_for('P2', 'S')
        g.alpha[1], g.beta[1] = 9., 1.
        g.alpha[2], g.beta[2] = 9., 1.
        for name in ('ES', 'SingleRandom', 'SingleUQ', 'WideRandom', 'WideUQ', 'WideDI', 'WideSkip'):
            t, c, info = select(name, g)
            self.assertEqual((t, c['decision_impact'], info['tied']), ('C', .25, 2))
        self.assertEqual(select('LegacyES', g)[0], 'B')
        g.alpha[5], g.beta[5] = 1., 9.
        self.assertEqual(select('SingleUQ', g, v=.01)[0], 'C')
        self.assertEqual(select('SingleRandom', g, v=.01)[0], 'B')

    def test_legacy_reference_all_masks(self):
        rng = np.random.default_rng(78611)
        base = m.BASE['P2']
        combos = [('LegacyES', 'ES'), ('LegacyG', 'G'), ('WideRandom', 'Random'),
                  ('WideUQ', 'Uncertainty'), ('WideDI','DI')]
        graphs = [graph_for(p) for p in SWAPS]
        for _ in range(25):
            g = graph_for('P2')
            g.alpha = rng.integers(1, 8, 25).astype(float).tolist()
            g.beta = rng.integers(1, 8, 25).astype(float).tolist()
            graphs.append(g)
        for g in graphs:
            provider = base.v11.TargetProvider(g, mutable=False)
            for bits in itertools.product('01', repeat=5):
                mask = ''.join(bits)
                achieved = dict(zip(TARGETS, map(bool, map(int, mask))))
                u, v = map(float, rng.random(2))
                for name, ref in combos:
                    t, c, _ = select(name, g, mask, u=u, v=v, ordinal=1)
                    t0, c0 = m.choose(base, ref, provider, achieved, ([u], None, [0, v]),
                                      0, 1, {}, 1, set(), set())
                    self.assertEqual((t, c and c['pair']), (t0, c0 and c0['pair']))
                    if c and name in ('LegacyES', 'WideDI'):
                        self.assertAlmostEqual(c['decision_impact'], c0.get(
                            'decision_impact', c0.get('selected_selector_score')))


if __name__ == '__main__':
    unittest.main(verbosity=2)
