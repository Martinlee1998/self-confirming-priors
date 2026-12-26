"""Matched five-target candidate sets, challenge clocks and draw keys."""
from __future__ import annotations

import math

TARGETS = 'ABCDE'
SWAPS = {'P1': 'AB', 'P2': 'BC', 'CD': 'CD', 'DE': 'DE'}
DEPTH = ('N', 'ES', 'G', 'Delay2', 'Delay3')
SELECTORS = ('SingleRandom', 'SingleUQ', 'WideRandom', 'WideUQ', 'WideDI', 'WideSkip')
LEGACY = ('LegacyES', 'LegacyG')
DELAY = {'G': 1, 'LegacyG': 1, 'Delay2': 2, 'Delay3': 3}
CONTROLS = ('N', 'F', 'O', 'S')


def specifications(suite, prior, ppo):
    if suite == 'study2':
        return ('N', 'S')
    if suite == 'study4':
        return ('N', 'LegacyES')
    if prior in ('P1', 'P2') and ppo:
        return DEPTH + SELECTORS + LEGACY
    return DEPTH


def initial(v11, prior, name):
    arm = {'O': 'O', 'F': 'F', 'S': 'D'}.get(name, 'U')
    if prior in ('P1', 'P2') or arm in ('O', 'D'):
        return v11.initial_graph(arm, prior if prior in ('P1', 'P2') else 'P2').to_json()
    state = v11.initial_graph('O', 'P2')
    state.arm = arm
    a, b = map(TARGETS.index, SWAPS[prior])
    for i, j in ((a, b), (b, a)):
        idx = v11._edge_index(i, j)
        state.alpha[idx], state.beta[idx] = state.beta[idx], state.alpha[idx]
    state.validate()
    return state.to_json()


def entropy(p):
    return -p * math.log(p) - (1-p) * math.log(1-p) if 0 < p < 1 else 0.


def fallback_impact(provider, achieved, distribution, i, j):
    # When no target is unblocked, the provider uses its minimum-penalty rule.
    import copy
    graph = copy.deepcopy(provider.graph)
    graph.alpha[i*5+j], graph.beta[i*5+j] = 1., 9.
    after = type(provider)(graph, mutable=False).distribution(achieved, 0)
    return .5 * sum(abs(a-b) for a, b in zip(distribution, after))


def choose(provider, achieved, name, history, world, masks, pairs, ordinal, ordinary_u, challenge_u):
    """Return (requested target, challenge metadata or None, query audit)."""
    mask = ''.join('1' if achieved[t] else '0' for t in TARGETS)
    dist = provider.distribution(achieved, 0)
    audit = dict(ordinary_u=ordinary_u, challenge_u=challenge_u, support=list(dist))

    def ordinary(reason):
        audit['reason'] = reason
        return provider.select(achieved, 0, ordinary_u), None, audit

    if name in CONTROLS:
        return ordinary('ordinary')
    if ordinal < DELAY.get(name, 0):
        return ordinary('delay')
    if mask in masks or len(pairs) >= 3:
        return ordinary('mask_or_budget')
    wide = name.startswith('Wide')
    missing = [i for i in range(5) if mask[i] == '0']
    p = provider.graph.probability
    blockers = {j: [i for i in missing if i != j and p(i, j) > .5] for j in missing}
    free = sum(not values for values in blockers.values())
    audit['n_unblocked'] = free
    candidates = []
    for j in missing:
        single = len(blockers[j]) == 1
        if not wide and not single:
            continue
        for i in blockers[j]:
            if dist[i] <= 0:
                continue
            pair = (TARGETS[j], TARGETS[i])
            key = '|'.join(sorted(pair))
            state = history.get(key, {})
            if key in pairs or state.get('retired') or state.get('cooldown_until_world', 0) >= world:
                continue
            if single:
                # With no unblocked goal, weakening i -> j makes j the sole root.
                impact = 1. / (free + 1) if free else 1. - dist[j]
            else:
                impact = 0. if free else fallback_impact(provider, achieved, dist, i, j)
            candidates.append(dict(pair=pair, pair_key=key, mask=mask,
                probe_target=pair[0], blocker=pair[1], evidence_edge=list(pair),
                evidence_edge_probability_before=p(j, i), decision_impact=impact,
                entropy=entropy(p(j, i)), n_blockers=len(blockers[j])))
    candidates.sort(key=lambda c: c['pair_key'])
    audit['candidates'] = [[c['probe_target'], c['blocker'], c['n_blockers'], c['decision_impact'],
                            c['evidence_edge_probability_before']] for c in candidates]
    if not candidates:
        return ordinary('empty')
    if name.endswith('Random'):
        tied = candidates
    else:
        criterion = 'entropy' if name.endswith('UQ') else 'decision_impact'
        best = max(c[criterion] for c in candidates)
        if name == 'WideSkip' and best == 0:
            return ordinary('all_zero')
        tied = [c for c in candidates if math.isclose(c[criterion], best, abs_tol=1e-12)]
    u = ordinary_u if name in LEGACY else challenge_u
    selected = tied[min(int(u * len(tied)), len(tied)-1)]
    audit.update(reason='challenge', draw='step' if name in LEGACY else 'decision',
                 tied=len(tied))
    return selected['probe_target'], selected, audit
