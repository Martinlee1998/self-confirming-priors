"""Fixed native replay: a single deposited graph shard or full-bank summary."""
import argparse,collections,gzip,hashlib,json
from pathlib import Path
from teacher import StableEnv
import eval_selector22 as e

def validate(folder,out):
    mark=json.loads((folder/'complete.json').read_text());meta=json.loads((folder/'start.json').read_text());expected=(mark['acquisition']+mark['evaluation'])//16;assert len(meta['evals'])==64 and meta['cuts']==[16,64]
    n=steps=0;diff=[];seen=set();phase=collections.Counter();raw=folder/'rows.jsonl.gz'
    with gzip.open(raw,'rt')as f,gzip.open(out.with_suffix('.jsonl.gz'),'xt',compresslevel=3)as w:
        for line in f:
            r=json.loads(line);ordinal=r['ordinal'];
            if (ordinal-1)%16:continue
            key=(r['phase'],r['arm'],r['cut'],r['stream'],r['seed']);assert key not in seen;seen.add(key);n+=1;phase[r['phase']]+=1
            env=StableEnv(seed=r['seed']);obs=env.reset();reset=e.reset_fingerprint(env,obs);hits={};ret=0.;term=False;errs=[];performed=0
            if reset!=r['reset_state_sha256']:errs.append('reset')
            for act in r['actions']:
                if term:errs.append('actions_after_native_terminal');break
                _,gain,term,info=env.step(int(act));ret+=float(gain);performed+=1
                for name,x in info['achievements'].items():
                    if x and name not in hits:hits[name]=performed
            if performed!=r['native_steps']:errs.append('step_count')
            if hits!=r['first_hit_steps']:errs.append('first_hits')
            if len(hits)!=r['coverage']:errs.append('coverage')
            if abs(ret-r['native_return'])>1e-6:errs.append('native_return')
            if r['stop_reason']in ('native_terminal','native_death') and not term:errs.append('missing_native_terminal')
            if hasattr(env,'close'):env.close()
            steps+=performed;result={'actor':r['actor'],'prior':r['prior'],'phase':r['phase'],'stream':r['stream'],'arm':r['arm'],'cut':r['cut'],'ordinal':ordinal,'seed':r['seed'],'actions':performed,'actions_sha256':hashlib.sha256(bytes(r['actions'])).hexdigest(),'observed_reset':reset,'replayed_hits':hits,'replayed_return':ret,'native_terminal':bool(term),'discrepancies':errs}
            if errs:result.update(expected_reset=r['reset_state_sha256'],expected_hits=r['first_hit_steps'],expected_return=r['native_return'],expected_steps=r['native_steps']);diff.append(dict(identity=key,errors=errs))
            w.write(json.dumps(result,separators=(',',':'))+'\n')
    assert n==expected and dict(phase)=={'acquisition':mark['acquisition']//16,'evaluation':mark['evaluation']//16};receipt={'actor':meta['actor'],'prior':meta['prior'],'streams':meta['streams'],'sampling':'ordinal 1,17,33,49 in every 64-world chain or frozen deployment','source_gzip_sha256':hashlib.sha256(raw.read_bytes()).hexdigest(),'physical_replays':n,'replayed_native_actions':steps,'new_policy_calls':0,'phase':phase,'discrepancies':diff,'passed':not diff}
    with out.open('x')as f:json.dump(receipt,f,indent=2);f.write('\n')
    print(meta['actor'],meta['prior'],meta['streams'],n,'discrepancies',len(diff),flush=True)

def sum_checks(folder,phase,out):
    rows=[json.loads(p.read_text())for p in sorted(folder.glob('*.json')) if ('continued_'in p.name)==(phase=='continued')];assert len(rows)==(4 if phase=='continued'else 24);n=sum(r['physical_replays']for r in rows);assert n==(448 if phase=='continued'else 2016);d={'phase':phase,'physical_replays':n,'native_actions':sum(r['replayed_native_actions']for r in rows),'new_policy_calls':0,'verified_shards':len(rows),'discrepancies':sum(len(r['discrepancies'])for r in rows),'passed':all(r['passed']for r in rows)}
    with out.open('x')as f:json.dump(d,f,indent=2);f.write('\n')
    print(d)

if __name__=='__main__':
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='mode',required=True);one=s.add_parser('one');one.add_argument('shard',type=Path);one.add_argument('--out',type=Path,required=True);sm=s.add_parser('summary');sm.add_argument('receipts',type=Path);sm.add_argument('phase',choices=['original','continued']);sm.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.mode=='one':validate(a.shard,a.out)
    else:sum_checks(a.receipts,a.phase,a.out)
