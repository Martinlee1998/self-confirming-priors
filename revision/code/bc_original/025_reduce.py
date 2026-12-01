"""Offline reconstruction of direct competence and paired schedule effects; standard library."""
import argparse,collections,gzip,json,os
from pathlib import Path

PAIRS=(('collect_wood','place_table'),('place_table','make_wood_pickaxe'),('make_wood_pickaxe','collect_stone'),('collect_stone','place_stone'))
FOCUS=('collect_wood','place_table','make_wood_pickaxe','collect_stone','place_stone','make_wood_sword','make_iron_sword','eat_cow')

def reduce(panel,folder,complete=False,continued=False):
    seen={};resets={};cost=collections.Counter()
    for mark in sorted((folder/panel).glob('*/*/complete.json')):
        m=json.loads(mark.read_text());assert m['panel']==panel;rows=0;steps=0
        if m['actor'].startswith('continued_')!=continued:continue
        with gzip.open(mark.parent/'rows.jsonl.gz','rt') as f:
            for l in f:
                r=json.loads(l);key=(r['actor'],r['stage'],r['source'],r['target'],r['arm'],r['seed']);assert key not in seen and r['actor']==m['actor'] and r['stage']==m['stage'];world=r['seed'];assert resets.setdefault(world,r['reset_sha256'])==r['reset_sha256']
                z=len(r['actions']);assert z<=1024 and all(0<=a<17 for a in r['actions']) and all(1<=n<=z for n in r['first_hits'].values());t=r['first_hits'].get(r['target'],1025)
                assert r['target_hit_192']==(t<=192) and r['target_hit_1024']==(t<=1024) and (r['stop']=='target_hit')==(t<=1024)
                if r['switch_after_step'] is not None:assert r['arm']=='defer' and r['first_hits'][r['source']]==r['switch_after_step']
                if r['arm']!='defer':assert r['switch_after_step'] is None
                del r['actions'];r['steps']=z;seen[key]=r;rows+=1;steps+=z
        assert rows==m['rows'] and steps==m['actions'];cost['rows']+=rows;cost['native_steps']+=steps
    groups=[]
    if panel=='dev':
        for actor,stage,target in sorted({(k[0],k[1],k[3])for k in seen}):
            a=[r for k,r in seen.items()if k[:2]==(actor,stage)and k[3]==target];assert len(a)==64 or not complete
            groups.append({'actor':actor,'stage':stage,'target':target,'worlds':len(a),'hit192':sum(r['target_hit_192']for r in a),'hit1024':sum(r['target_hit_1024']for r in a),'native_steps':sum(r['steps']for r in a),'stops':collections.Counter(r['stop']for r in a)})
        if complete:assert len(groups)==(4 if continued else 27)*8 and cost['rows']==(4 if continued else 27)*8*64
    else:
        for actor,stage,src,target in sorted({k[:4]for k in seen}):
            a={k[-1]:r for k,r in seen.items()if k[:5]==(actor,stage,src,target,'now')};b={k[-1]:r for k,r in seen.items()if k[:5]==(actor,stage,src,target,'defer')};assert a.keys()==b.keys();assert not complete or set(a)==set(range(42210000,42210128))
            for h in (192,1024):
                c=collections.Counter();first=[]
                for s,x in a.items():
                    y=b[s];assert x['reset_sha256']==y['reset_sha256'] and x['action_uniform_sha256']==y['action_uniform_sha256'];tx=x['first_hits'].get(target,1025);ty=y['first_hits'].get(target,1025);hx=tx<=h;hy=ty<=h;bucket=('both'if hx and hy else 'now_only'if hx else 'defer_only'if hy else 'neither');c[bucket]+=1
                    c['now_restricted_steps']+=min(tx,h+1);c['defer_restricted_steps']+=min(ty,h+1);c['now_actual_steps']+=min(x['steps'],h);c['defer_actual_steps']+=min(y['steps'],h);c['now_incidental_source']+=x['first_hits'].get(src,1025)<=h;c['defer_source_reached']+=y['first_hits'].get(src,1025)<=h;c['now_physical_counterexamples']+=hx and not x['source_before_target_when_target_hit'];c['defer_physical_counterexamples']+=hy and not y['source_before_target_when_target_hit']
                groups.append({'actor':actor,'stage':stage,'source':src,'target':target,'horizon':h,'paired_maps':len(a),'now_hit':c['both']+c['now_only'],'defer_hit':c['both']+c['defer_only'],'now_minus_defer_hit_rate':(c['now_only']-c['defer_only'])/len(a),'now_minus_defer_restricted_steps':(c['now_restricted_steps']-c['defer_restricted_steps'])/len(a),**{k:c[k]for k in ('both','now_only','defer_only','neither','now_actual_steps','defer_actual_steps','now_incidental_source','defer_source_reached','now_physical_counterexamples','defer_physical_counterexamples')}})
        if complete:assert len(groups)==11*4*2 and cost['rows']==11264
    return {'panel':panel,'complete_required':complete,'cost':cost,'distinct_native_maps':len(resets),'groups':groups}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel',choices=['timing','dev']);p.add_argument('folder',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--complete',action='store_true');p.add_argument('--continued',action='store_true');a=p.parse_args();r=reduce(a.panel,a.folder,a.complete,a.continued)
    if a.out.exists():raise FileExistsError(a.out)
    pending=a.out.with_name(a.out.name+'.writing')
    with pending.open('x')as f:json.dump(r,f,indent=2,allow_nan=False);f.write('\n')
    os.link(pending,a.out);pending.unlink()
    print('verified',len(r['groups']),r['cost'])
