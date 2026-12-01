"""Independent physics check, first prequalified world in each complete actor/prior/stream/phase."""
import argparse
import itertools
import json
from pathlib import Path
from engine import ACTORS,ARMS,HERE,STREAMS,m

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--actors',nargs='+',type=int,default=ACTORS)
    ap.add_argument('--out',type=Path,required=True);v=ap.parse_args()
    m.ensure_sources()
    bank={(q['stream'],q['phase']):q['eligible'][0] for q in m.read(HERE/'formal/bank.json')}
    nr=0;actions=0
    for actor,pr,s,phase in itertools.product(v.actors,('P1','P2'),STREAMS,('acq','eval')):
        first=bank[s,phase];world=first['world'];base=m.BASE[pr]
        row=m.read(HERE/'formal'/str(actor)/f'{pr}_{s}'/f'{phase}_{world}.json')
        for i,arm in enumerate(ARMS):
            a=row['arms'][arm];hand=m.replay_prefix(world,first['prefix'],ordinal=i)
            try:
                assert m.start_digest(hand,first['prefix'])==first['digest']==row['start_digest']
                h=dict.fromkeys(base.TARGETS);reward_sum=0.;done=False
                for idx,action in enumerate(a['actions'],1):
                    assert not done
                    _,r,done,_=hand.step(action);done=bool(done or hand.terminal);reward_sum+=float(r)
                    mask=base._achievement_state(hand.achievements)
                    for target,hit in mask.items():
                        if hit and h[target] is None:h[target]=idx
                assert h==a['first_hit_steps'] and mask==a['final_achievements'] and reward_sum==a['native_return']
                assert done==(a['stop_reason'] in ('E_HIT','TERMINAL'))
                nr+=1;actions+=len(a['actions'])
            finally:hand.close()
    result=dict(physics_replay_passed=True,selection='first prespecified admitted world per actor, reversal, stream and phase',
                actors=v.actors,physical_replays=nr,primitive_actions=actions)
    with v.out.open('x',encoding='utf8') as handle:json.dump(result,handle,indent=2)
    print(json.dumps(result))
if __name__=='__main__':main()
