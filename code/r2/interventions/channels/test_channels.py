"""Small, CPU-only checks for the crossed-graph design."""
from itertools import permutations, product
import unittest

from channels22 import ARMS, CHANNELS, FITS, BANKS, rank_candidates
from reduce_channels import reconstruct, summarize, verify_pairing


def matrices(names, edges):
    incoming = {x:{i for i,j in edges if j == x} for x in names}
    p = {(i,j):.9 if (i,j) in edges else .1 for i,j in permutations(names,2)}
    return incoming, p


class ChannelsTest(unittest.TestCase):
    def test_rank_graph_cannot_veto(self):
        # A is blocked by C for ranking only. It still unlocks B.
        names = tuple('ABC')
        e = matrices(names,['AB','CA'])[0]
        r = matrices(names,['AB'])[0]
        mask = dict.fromkeys(names,False)
        self.assertEqual(rank_candidates(r,e,mask,['A','C']),
                         (['A','C'],{'A':1,'C':1},False))
        self.assertEqual(rank_candidates(e,r,mask,['C']),(['C'],{'C':0},False))

    def test_no_roots(self):
        names = tuple('ABCD')
        e = matrices(names,['AB','BA','AC','AD'])[0]
        r = matrices(names,[])[0]
        mask = dict.fromkeys(names,False)
        # No eligibility roots: preserve the fallback without reranking.
        self.assertEqual(rank_candidates(e,r,mask,['B','C']),(['B','C'],{},True))
        # No ranking roots: unlocking an entire cycle is not required.
        self.assertEqual(rank_candidates(r,e,mask,list(names)),
                         (['A'],dict(A=3,B=1,C=0,D=0),False))

    def test_all_three_node_edits(self):
        names = tuple('ABC')
        pairs = tuple(permutations(names,2))
        for flags in product(range(3), repeat=len(pairs)):
            mats = {'E':matrices(names,[e for e,k in zip(pairs,flags) if k>0]),
                    'R':matrices(names,[e for e,k in zip(pairs,flags) if k==2])}
            for m in range(7):
                mask = {v:bool(m&(1<<i)) for i,v in enumerate(names)}
                left = {v for v in names if not mask[v]}
                for x,y in CHANNELS.values():
                    support, winners, scores, fb = reconstruct(names,mats,x,y,left)
                    self.assertEqual(rank_candidates(mats[x][0],mats[y][0],mask,support),
                                     (winners,scores,fb))

    def test_fit_decomposition(self):
        levels = [8,3,5,1]
        rows = [dict(fit=f,bank=b,arm=a,coverage=levels[i]+offset)
                for b in BANKS for offset,f in enumerate(FITS)
                for i,a in enumerate(ARMS) for _ in range(256)]
        result = summarize(rows,FITS)
        for bank in BANKS:
            d=result[bank]['effects']
            self.assertEqual(d['total']['by_fit'],[7]*4)
            self.assertEqual(d['eligibility_only']['mean'],2)
            self.assertEqual(d['ranking_only']['mean'],4)
            self.assertEqual(d['interaction']['interval'],[1.,1.])

    def test_prefix_divergence(self):
        from channels22 import FP
        row = dict.fromkeys(FP,'same')
        row.update(seed=1,stream=0,actions=[0],first_hit_steps={},
                   decisions=[dict(start_step=0,end_step=1,target='A',reason='end')])
        self.assertEqual(verify_pairing({'a':row,'b':row}),1)
        with self.assertRaisesRegex(AssertionError,'prefix fork'):
            verify_pairing({'a':row,'b':dict(row,actions=[1])})


if __name__ == '__main__':
    unittest.main()
