"""Offline comparison of each saved engine replay with its original primitive-action row."""
import argparse,collections,gzip,hashlib,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('capacity_root',type=Path);p.add_argument('--partial',action='store_true');p.add_argument('--out',required=True,type=Path);a=p.parse_args();root=a.capacity_root;totals=collections.Counter();bad=[];shards=0
    for mark in sorted((root/'fixed_replay').glob('*.json')):
        receipt=json.loads(mark.read_text());key=mark.stem;orig=root/'graph'/Path(*key.split('__'))/'rows.jsonl.gz';assert hashlib.sha256(orig.read_bytes()).hexdigest()==receipt['source_gzip_sha256'];expected={}
        with gzip.open(orig,'rt')as f:
            for ln in f:
                r=json.loads(ln)
                if (r['ordinal']-1)%16:continue
                k=r['phase'],r['stream'],r['arm'],r['cut'],r['seed'];assert k not in expected;expected[k]=r
        seen=set();steps=0;diff=[]
        with gzip.open(mark.with_suffix('.jsonl.gz'),'rt')as f:
            for ln in f:
                v=json.loads(ln);k=v['phase'],v['stream'],v['arm'],v['cut'],v['seed'];r=expected[k];assert k not in seen;seen.add(k);assert hashlib.sha256(bytes(r['actions'])).hexdigest()==v['actions_sha256'];steps+=v['actions'];assert v['ordinal']in (1,17,33,49)
                ok=(v['observed_reset']==r['reset_state_sha256']and v['actions']==r['native_steps']and v['replayed_hits']==r['first_hit_steps']and abs(v['replayed_return']-r['native_return'])<=1e-6 and (r['stop_reason']not in ('native_terminal','native_death')or v['native_terminal']))
                if not ok:diff.append((k,v['discrepancies']))
                assert ok==(not v['discrepancies'])
        assert seen==expected.keys()and len(seen)==receipt['physical_replays'] and steps==receipt['replayed_native_actions'] and len(diff)==len(receipt['discrepancies'])and receipt['passed']==(not diff);shards+=1;q='continued'if receipt['actor'].startswith('continued_')else 'original';totals[q+'_replays']+=len(seen);totals[q+'_actions']+=steps
        if diff:bad.append(dict(shard=key,failures=diff))
    if not a.partial:assert shards==28 and totals['original_replays']==2016 and totals['continued_replays']==448
    report={'complete':not a.partial,'shards':shards,'raw_replay_ledger_consistent':True,'all_native_state_reward_hit_checks_match':not bad,'recorded_discrepancies':bad,'actual_cost':totals,'new_policy_calls':0}
    with a.out.open('x')as f:json.dump(report,f,indent=2);f.write('\n')
    print('Native replay ledger rows matched:',dict(totals),'discrepant groups',len(bad))

if __name__=='__main__':main()
