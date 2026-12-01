"""Deterministic boundary checks; does not read any formal rollout outcomes."""
from itertools import product
import json
import math
import numpy as np
import run


def main():
    run.ensure_sources()
    for prior, base in run.BASE.items():
        state=base._initial_corrupt_graph()
        before=state.to_json()
        graph=base.v11.TargetProvider(state,mutable=True)
        w=33995002
        mask=dict.fromkeys('ABCDE',False)
        uniforms=(np.full(10001,.05),np.full(10001,.42),np.full(10001,.95))
        def choose(arm,ordinal=0,used_masks=None,used_pairs=None,history=None,provider=graph):
            return run.choose(base,arm,provider,mask,uniforms,0,ordinal,history or {},w,
                              used_masks or set(),used_pairs or set())
        ordinary, legacy, pairs=('B','A',('A|B','B|C','B|D','B|E')) if prior=='P1' else (
                                  'A','C',('A|B','A|C','A|D','A|E'))
        assert choose('N')==(ordinary,None)
        assert choose('U',provider=None)==('A',None)
        assert choose('G')==(ordinary,None)
        assert choose('ES')==choose('G',ordinal=1)
        assert choose('ES')[0]==choose('DI')[0]==legacy
        assert choose('Random')[0]==choose('Uncertainty')[0]=='E'
        assert math.isclose(choose('DI')[1]['selected_selector_score'],.5)
        assert tuple(choose('Random')[1]['candidate_pair_keys'])==pairs
        for a in run.CHALLENGE_ARMS:
            if a=='G':
                continue
            assert choose(a,used_masks={'00000'})==(ordinary,None)
            assert choose(a,used_pairs={'A|B','A|C','A|D'})==(ordinary,None)
        scored=choose('DI')[1]
        assert choose('DI',history={scored['pair_key']:{'cooldown_until_world':w}})[1]['pair_key']!=scored['pair_key']
        assert choose('DI',history={scored['pair_key']:{'retired':True}})[1]['pair_key']!=scored['pair_key']
        assert state.to_json()==before  # even counterfactual scorers never mutate the provider
        for bits in product((False,True),repeat=5):
            achieved=dict(zip('ABCDE',bits))
            unfinished=[k for k,y in achieved.items() if not y]
            for i,expected in enumerate(unfinished or [None]):
                tu=np.full(10001,(i+.5)/len(unfinished) if unfinished else .5)
                assert run.choose(base,'U',None,achieved,(tu,None,None),0,0,{},w,set(),set())==(expected,None)
        s=run.SEA.recover_graph_from_orders([['B'],['A','C'],['C','B']],base.v11)
        assert s.probability(0,2)==s.probability(2,1)==2/3 and s.probability(2,0)==1/3
        assert s.probability(0,1)==s.probability(1,0)==.5
    print(json.dumps(dict(tests='candidate_orientation_cap_tie_U_all_32_masks_SEA',passed=True)))


if __name__=='__main__':
    main()
