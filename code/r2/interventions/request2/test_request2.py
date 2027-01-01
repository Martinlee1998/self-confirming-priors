"""Unit checks for request indexing, outcome reconstruction and paired inference."""
from itertools import product
import unittest

import request2 as runner
import reduce_request2 as reader


class SwitchTests(unittest.TestCase):
    def test_schedule_is_one_based(self):
        table={'constant_R':'RRRR','second_E':'RERR','second_R':'EREE','constant_E':'EEEE'}
        for arm,pattern in table.items():
            for i,expected in enumerate(pattern,1):
                self.assertEqual(runner.rank_at(arm,i),expected)
                self.assertEqual(reader.ranking(arm,i),expected)
            self.assertEqual(runner.rank_at(arm,24),pattern[-1])
        self.assertEqual(runner.ARMS['replay'],list(reader.CONSTANT))
        self.assertEqual(runner.ARMS['confirmation'],list(reader.ARMS))
        self.assertEqual(runner.BANKS,dict(replay=42711000,confirmation=42911000))

    def test_eligibility_is_not_reset(self):
        names=['a','b','c','d']
        E={'a':set(),'b':set(),'c':{'a'},'d':{'b'}}
        R={'a':set(),'b':set(),'c':set(),'d':{'b'}}
        mask=dict.fromkeys(names,False)
        x=runner.rank_candidates(E,R,mask,['a','b'])
        self.assertEqual(x,(['b'],{'a':0,'b':1},False))
        self.assertEqual(reader.score(names,{'E':(E,{}),'R':(R,{})},set(names),'R'),
                         (['a','b'],x[1],x[0],x[2]))
        self.assertEqual(runner.rank_candidates(E,E,mask,['a','b'])[0],['a','b'])

    def test_no_roots(self):
        names=['a','b']
        E={'a':{'b'},'b':{'a'}}
        R={'a':set(),'b':{'a'}}
        cost={('a','b'):.9,('b','a'):.7}
        mask=dict.fromkeys(names,False)
        self.assertEqual(runner.rank_candidates(E,R,mask,['a']),(['a'],{},True))
        self.assertEqual(reader.score(names,{'E':(E,cost),'R':(R,{})},set(names),'R'),
                         (['a'],{},['a'],True))

    def test_unreached_request_and_interaction(self):
        rows=[]
        for fit,stream,seed in product(reader.FITS,range(4),range(42911000,42911064)):
            two=seed%2
            d=fit-reader.FITS[0]
            for arm,value in zip(reader.ARMS,[0,2+d,1,5+d],strict=True):
                second=('place_plant' if reader.ranking(arm,2)=='E' else 'water')
                rows.append(dict(fit=fit,stream=stream,seed=seed,arm=arm,
                    coverage=value*two,first='wood',second=second if two else '',
                    requests=1+two,plant=0,wood_pickaxe=0,collect_stone=0,placement=0))
        summary=reader.aggregate(rows)
        self.assertEqual(summary['diagnostics']['matched'],1024)
        self.assertEqual(summary['diagnostics']['changed_request2'],512)
        self.assertEqual(summary['second']['second_E']['no_request'],512)
        effects=summary['effects']
        self.assertEqual(effects['second_given_R']['by_fit'],[1.,1.5,2.,2.5])
        self.assertEqual(effects['second_given_R']['mean'],1.75)
        self.assertEqual(effects['second_given_R']['interval'],[1.25,2.25])
        self.assertEqual(effects['second_given_E']['mean'],2.75)
        self.assertEqual(effects['interaction']['mean'],1.)
        self.assertEqual(effects['others_given_R']['mean'],.5)
        self.assertEqual(effects['others_given_E']['mean'],1.5)
        self.assertEqual(effects['total']['mean'],3.25)
        with self.assertRaises(AssertionError):
            reader.aggregate(rows[:-1])

    def test_replay_checks_behavior_not_arm_name_or_runtime(self):
        old=dict(arm='lock_E_rank_E',decisions=[dict(target='a')],actions=[1],seconds=2)
        new=dict(arm='constant_E',decisions=[dict(target='a',ranking_graph='E')],actions=[1],seconds=3)
        self.assertFalse(reader.replay_diff(new,old))
        new['actions']=[3]
        self.assertEqual(reader.replay_diff(new,old),['actions'])

    def test_prefix_fork_logged(self):
        def fake(action):
            data={k:'fixed' for k in reader.TAPES}
            data.update(decisions=[dict(target='wood',start_step=0,end_step=1,
                        reason='test',target_hit=False)],actions=[action],first_hit_steps={})
            return data
        self.assertFalse(reader.check_pairing({'a':fake(1),'b':fake(1)}))
        self.assertEqual(reader.check_pairing({'a':fake(1),'b':fake(2)}),[['a','b',1]])


if __name__=='__main__':
    unittest.main()
