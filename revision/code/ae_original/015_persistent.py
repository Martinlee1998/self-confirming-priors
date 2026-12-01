"""Scheduling-only persistent soft projection, without modifying numeric counts."""
import itertools
from engine import e, proposal, SLOTS


class EffectiveGraph:
    def __init__(self, graph, soft):
        self.numeric=graph
        self.soft=frozenset((e.IDX[a], e.IDX[b]) for a,b in soft)

    def probability(self, i, j):
        return .01 if (i,j) in self.soft else self.numeric.probability(i,j)


class GatedProvider(e.TargetProvider):
    def __init__(self, graph, mutable, soft):
        super().__init__(graph,mutable=mutable)
        self.effective=e.TargetProvider(EffectiveGraph(graph,soft),mutable=False)

    def distribution(self, achieved, target_age):
        return self.effective.distribution(achieved,target_age)


class PersistentEpisode(e.Episode):
    """Only ordinary scheduling uses the effective projection; all evidence is numeric."""
    def select(self):
        assert self.mode=='N'
        if not isinstance(self.provider,GatedProvider):
            self.provider=GatedProvider(self.provider.graph,self.mutable,self.soft)
        return super().select()


def kat():
    p0={}
    for slot in SLOTS:
        _,p,soft=proposal(slot)
        g=e.new_graph(p)
        h=EffectiveGraph(g,soft)
        assert all(h.probability(i,j)==g.probability(i,j) for i,j in itertools.product(range(e.NODES),repeat=2))
        p0[slot]=len(soft)
    a,b,c=e.TARGETS[:3]
    mask={x:x not in (a,b,c) for x in e.TARGETS}
    q={(a,b):.8,(b,c):.8,(c,a):.8}
    soft={(a,c)}
    ordinary=e.TargetProvider(e.new_graph(q),mutable=False)
    before=ordinary.distribution(mask,0)
    assert sum(v>0 for v in before)==3
    g=e.new_graph({**q,(a,c):.99})
    raw=e.TargetProvider(g,mutable=False)
    baseline=g.to_json()
    assert raw.distribution(mask,0)!=before
    locked=GatedProvider(g,True,soft)
    assert locked.distribution(mask,0)==before
    assert g.to_json()==baseline and g.probability(e.IDX[a],e.IDX[c])==.99
    gate=e.new_graph({(a,b):.99})
    only={x:x not in (a,b) for x in e.TARGETS}
    assert e.TargetProvider(gate,mutable=False).distribution(only,0)[e.IDX[b]]==0
    assert GatedProvider(gate,True,{(a,b)}).distribution(only,0)[e.IDX[b]]==.5
    return dict(passed=True,matching_initial_effective_probabilities=6*e.NODES**2,
                promoted_soft_edge_block_and_fallback_masked=True,untouched_numeric_graph=True,
                explicitly_soft_by_slot=p0)
