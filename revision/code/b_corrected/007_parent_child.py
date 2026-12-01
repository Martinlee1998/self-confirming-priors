"""Paired map contrasts for the separately identified four related second-phase endpoints."""
import argparse,collections,gzip,json
from pathlib import Path

GOALS=('eat_cow','place_stone');FOCUS=('collect_wood','place_table','make_wood_pickaxe','collect_stone','place_stone','make_wood_sword','make_iron_sword','eat_cow')
def load(path):
    with gzip.open(path,'rt') as f:
        for row in f:yield json.loads(row)
def summarize(base):
    result=[];dev=[];structure=[]
    for seed in range(42110001,42110005):
        graphs=[];dem=[];snaps=[]
        for kind,stage in [('enriched',20000),('continued',40000)]:
            a=f'{kind}_{seed}';g=base/'capacity/graph'/a/'pro2';assert (g/'complete.json').exists();r={};nodes=json.loads((g/'start.json').read_text())['target_order'];pairs=(('make_iron_sword','eat_cow'),('collect_stone','place_stone'));gs={}
            for row in json.loads((g/'frozen_graphs.json').read_text()):
                for left,right in pairs:
                    i=22*nodes.index(left)+nodes.index(right);alpha,beta=row['graph']['alpha'][i],row['graph']['beta'][i];gs[row['stream'],row['arm'],row['cut'],left,right]=alpha/(alpha+beta)
            snaps.append(gs)
            for x in load(g/'rows.jsonl.gz'):
                if x['phase']!='evaluation':continue
                key=x['stream'],x['arm'],x['cut'],x['seed'];assert key not in r;r[key]=(x['reset_state_sha256'],x['decision_uniform_sha256'],x['first_hit_steps'],x['coverage'],x['native_steps'])
            assert len(r)==4*5*64;graphs.append(r);d={};folder=base/'request_timing/dev'/f'{a}_{stage}'/'part_0_of_1';assert (folder/'complete.json').exists()
            for x in load(folder/'rows.jsonl.gz'):
                key=x['target'],x['seed'];assert key not in d;d[key]=(x['reset_sha256'],x['action_uniform_sha256'],x['first_hits'].get(x['target'],1025))
            assert len(d)==8*64;dem.append(d)
        gs0,gs1=snaps;assert gs0.keys()==gs1.keys();structure.extend({'initialization':seed,'stream':s,'arm':a,'budget':k,'source':src,'target':tar,'parent_p':v,'child_p':gs1[s,a,k,src,tar],'parent_active':v>.5,'child_active':gs1[s,a,k,src,tar]>.5}for (s,a,k,src,tar),v in sorted(gs0.items()))
        old,new=graphs;assert old.keys()==new.keys();cells={}
        for (stream,arm,k,world),x in old.items():
            y=new[stream,arm,k,world];assert x[:2]==y[:2]
            for goal in GOALS:
                left=goal in y[2];right=goal in x[2];key=stream,arm,k,goal;c=cells.setdefault(key,collections.Counter());c['maps']+=1;c['child_only']+=left and not right;c['parent_only']+=right and not left;c['both']+=left and right;c['neither']+=not left and not right;c['child_minus_parent_coverage_sum']+=y[3]-x[3];c['child_minus_parent_actions_sum']+=y[4]-x[4]
        result.extend(dict(initialization=seed,stream=s,arm=a,budget=k,target=t,**c)for (s,a,k,t),c in sorted(cells.items()));old,new=dem;assert old.keys()==new.keys();dc={}
        for (goal,world),x in old.items():
            y=new[goal,world];assert x[:2]==y[:2]
            for h in (192,1024):
                l=y[2]<=h;r=x[2]<=h;c=dc.setdefault((goal,h),collections.Counter());c['maps']+=1;c['child_only']+=l and not r;c['parent_only']+=r and not l;c['both']+=l and r;c['neither']+=not l and not r;c['child_minus_parent_restricted_steps_sum']+=min(y[2],h+1)-min(x[2],h+1)
        dev.extend(dict(initialization=seed,target=t,horizon=h,**c)for (t,h),c in sorted(dc.items()))
    return {'independent_initializations':4,'child_is_new_initialization':False,'intervention':'20k additional Adam-restart updates on same enriched corpus','pro2_focal_endpoints':structure,'pro2_frozen_behavior':result,'direct_competence':dev}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('experiments_root',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=summarize(a.experiments_root)
    with a.out.open('x')as f:json.dump(r,f,indent=2,allow_nan=False);f.write('\n')
    print(len(r['pro2_focal_endpoints']),len(r['pro2_frozen_behavior']),len(r['direct_competence']))
