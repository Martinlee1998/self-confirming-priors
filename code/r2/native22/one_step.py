"""Graph-only deployment rule. The graph and standard candidate set are given."""
from collections import Counter


def blockers(graph, targets):
    a, b = graph["alpha"], graph["beta"]
    n = len(targets)
    return {t: frozenset(x for i,x in enumerate(targets)
                         if i != j and a[i*n+j] / (a[i*n+j]+b[i*n+j]) > .5)
            for j,t in enumerate(targets)}


def one_step(active, mask, ordinary):
    """A root unlocks t iff it is the sole remaining active predecessor of t."""
    left = {t for t in active if not mask[t]}
    remaining = {t: active[t] & left for t in left}
    roots = {t for t in left if not remaining[t]}
    assert ordinary and set(ordinary).issubset(left)
    if not roots:
        # Do not reinterpret the least-obstruction fallback as newly eligible.
        return ordinary, {}, True
    assert roots == set(ordinary)
    counts = Counter(next(iter(x)) for x in remaining.values() if len(x) == 1)
    scores = {x: counts[x] for x in ordinary}
    best = max(scores.values())
    return [t for t in ordinary if scores[t] == best], scores, False


def inverse(choices, uniform):
    assert 0 <= uniform < 1 and choices
    cumulative = 0.
    for t in choices:
        cumulative += 1. / len(choices)
        if uniform < cumulative:
            return t
    return choices[-1]
