"""Portable raw-only K0/K16/K64 graph, exposure, frozen-goal and cost reduction."""
import argparse,collections,gzip,json,math,os
from pathlib import Path

PAIRS=(('make_iron_sword','eat_cow'),('collect_stone','place_stone'))
LEGACY=('legacy_41101001','legacy_41101002');PRIMARY=set(LEGACY)|{'script'}|{f'enriched_4211000{i}'for i in range(1,5)};SECONDARY={f'{k}_4211000{i}'for k in ('archived','enriched512')for i in (1,2)}
def prob(g,i):return g['alpha'][i]/(g['alpha'][i]+g['beta'][i])
def targets(mask):return tuple(k for k,v in mask.items()if v)

def reduce(root,complete=True,continued=False):
    agg={};resets={};draws={};cost=collections.Counter();graph_count=0;seen=set();matched={}
    for mark in sorted((root/'graph').rglob('complete.json')):
        folder=mark.parent;meta=json.loads((folder/'start.json').read_text());receipt=json.loads(mark.read_text());actor=meta['actor'];prior=meta['prior'];nodes=meta['target_order'];extra=actor.startswith('continued_')
        if extra!=continued:continue
        assert len(nodes)==22 and (actor in PRIMARY or ((actor in SECONDARY or extra) and prior=='pro2'))
        snaps={(v['stream'],v['arm'],v['cut']):v['graph'] for v in json.loads((folder/'frozen_graphs.json').read_text())};last={};n=collections.Counter();first_boundary={};initial=meta['initial_graph'];ix={a:nodes.index(a[0])*22+nodes.index(a[1])for a in PAIRS};cuts=meta['cuts'];assert cuts==[16,64]
        for s in meta['streams']:assert snaps[s,'initial',0]==initial
        def active(g):return {i for i,(a,b) in enumerate(zip(g['alpha'],g['beta']))if i//22!=i%22 and a>b}
        base_active=active(initial);global_switch={k:(len(x),len(x-base_active),len(base_active-x))for k,g in snaps.items() for x in [active(g)]}
        with gzip.open(folder/'rows.jsonl.gz','rt')as f:
            for line in f:
                r=json.loads(line);assert actor==r['actor']and prior==r['prior'];phase=r['phase'];s=r['stream'];arm=r['arm'];world=r['seed'];ord=r['ordinal'];cut=r['cut'];key=(actor,prior,s,arm,phase,cut,world);assert key not in seen;seen.add(key)
                assert resets.setdefault(world,r['reset_state_sha256'])==r['reset_state_sha256'];assert draws.setdefault((world,s),r['decision_uniform_sha256'])==r['decision_uniform_sha256'];z=r['native_steps'];assert z==len(r['actions'])<=1024;hits=r['first_hit_steps'];assert len(hits)==r['coverage']and all(1<=v<=z for v in hits.values());n[phase]+=1;n['actions']+=z
                if phase=='acquisition':
                    assert world==42130000+1000*s+ord-1 and 1<=ord<=64 and cut is None;assert r['graph_start']==last.get((s,arm),initial);last[s,arm]=r['graph_end']
                    if ord in cuts:assert last[s,arm]==snaps[s,arm,ord]
                    for p,i in ix.items():
                        x,y=map(hits.get,p);fw=x is not None and y is not None and x<y;rev=x is not None and y is not None and y<x
                        assert math.isclose(r['graph_end']['alpha'][i]-r['graph_start']['alpha'][i],int(fw),abs_tol=1e-7);assert math.isclose(r['graph_end']['beta'][i]-r['graph_start']['beta'][i],int(rev),abs_tol=1e-7)
                        st=prob(r['graph_start'],i)>.5;end=prob(r['graph_end'],i)>.5
                        if st!=end:first_boundary.setdefault((s,arm,p),ord)
                        for K in cuts:
                            if ord>K:continue
                            k=(actor,prior,s,arm,K,*p);v=agg.setdefault(k,collections.Counter());v['acq_worlds']+=1;v['acq_native_actions']+=z;v['acq_source_hit']+=x is not None;v['acq_target_hit']+=y is not None;v['paired_forward']+=fw;v['paired_reverse']+=rev;v['paired_same_step']+=x is not None and x==y;v['neither_endpoint_hit']+=x is None and y is None;v['target_without_source']+=y is not None and x is None;v['source_without_target']+=x is not None and y is None
                            for d in r['decisions']:
                                if not d['mask'][p[1]]:
                                    v['decisions_target_unfinished']+=1;v['source_ordinary_eligible']+=p[0] in d['ordinary_support'];v['target_ordinary_eligible']+=p[1] in d['ordinary_support'];v['target_es_candidate']+=any(c.get('probe_target')==p[1] for c in d['candidates']);v['direct_target_requests']+=d['target']==p[1]
                            for c in r.get('ES_pair_credits',[]):
                                if c['discriminating'] and set(c['record_after']['pair'])==set(p):
                                    v['credited_focal_challenges']+=1;v['credited_aim_forward'if tuple(c['record_after']['pair'])==p else 'credited_aim_reverse']+=1
                else:
                    assert phase=='evaluation' and world==42140000+ord-1 and 1<=ord<=64 and r['graph_start']==r['graph_end']==snaps[s,arm,cut] and not r['paired_commits'];acts=hits.keys();sg=snaps[s,arm,cut]
                    for p,i in ix.items():
                        k=(actor,prior,s,arm,cut,*p);v=agg.setdefault(k,collections.Counter());v['eval_worlds']+=1;v['eval_native_actions']+=z;v['eval_coverage_sum']+=len(hits);v['eval_native_return_sum']+=r['native_return'];v['eval_target_hits']+=p[1] in acts;v['eval_source_hits']+=p[0] in acts;v['eval_source_removed_from_target_evidence']+=p[1] in acts and (p[0]not in acts or hits[p[1]]<hits[p[0]])
                        for goal in acts:v['eval_hit_'+goal]+=1
                        v['source_to_target_probability']=prob(sg,i);v['source_to_target_active']=prob(sg,i)>.5;v['initial_probability']=prob(initial,i);v['first_focal_threshold_crossing_world']=first_boundary.get((s,arm,p),0) if first_boundary.get((s,arm,p),0)<=cut else 0
                        v['whole_graph_active_edges'],v['whole_graph_newly_active_vs_initial'],v['whole_graph_newly_inactive_vs_initial']=global_switch[s,arm,cut]
                        matched.setdefault((actor,prior,s,*p,world),{})[arm,cut]=(int(p[1] in hits),len(hits),z)
        for name in ('acquisition','evaluation','actions'):assert n[name]==receipt[name];cost[name]+=n[name]
        graph_count+=len(meta['streams'])*2
    groups=[]
    for k,v in sorted(agg.items()):
        a,p,s,arm,K,g,t=k;assert v['eval_worlds']==64 and v['acq_worlds']==(K if K else 0);assert sum(v[field]for field in ('paired_forward','paired_reverse','paired_same_step','neither_endpoint_hit','target_without_source','source_without_target'))==K
        for goal in nodes:v.setdefault('eval_hit_'+goal,0)
        groups.append(dict(actor=a,prior=p,stream=s,arm=arm,budget=K,source=g,target=t,**dict(v),eval_coverage_mean=v['eval_coverage_sum']/64))
    comparisons={}
    for (actor,prior,s,source,target,world),cell in sorted(matched.items()):
        for K in (16,64):
            assert ('initial',0)in cell and ('N_paired',K)in cell and ('ES_paired',K)in cell
            panel=[(('ES_paired',K),('N_paired',K),'ES_minus_N'),(('N_paired',K),('initial',0),'N_minus_fixed'),(('ES_paired',K),('initial',0),'ES_minus_fixed')]
            if K==64:panel.extend([((arm,64),(arm,16),arm+'_64_minus_16')for arm in ('N_paired','ES_paired')])
            for left,right,tag in panel:
                a,b=cell[left],cell[right];k=(actor,prior,s,source,target,K,tag);v=comparisons.setdefault(k,collections.Counter());v['maps']+=1;v['hit_gain']+=a[0]>b[0];v['hit_loss']+=a[0]<b[0];v['hit_tie']+=a[0]==b[0];v['coverage_difference_sum']+=a[1]-b[1];v['action_difference_sum']+=a[2]-b[2]
    cc=[dict(zip(('actor','prior','stream','source','target','budget','contrast'),k),**dict(v))for k,v in sorted(comparisons.items())];assert all(c['maps']==64 for c in cc)
    if complete:
        expected=(32,2048,5120,160) if continued else (144,9216,23040,720)
        assert (graph_count,cost['acquisition'],cost['evaluation'],len(groups))==expected
    actor_effects={}
    if not continued:
        for seed in (42110001,42110002):
            for left,right in [('enriched','enriched512'),('enriched512','archived'),('enriched','archived')]:
                la=f'{left}_{seed}';ra=f'{right}_{seed}'
                for (actor,prior,s,source,target,world),cell in matched.items():
                    if actor!=la or prior!='pro2' or (ra,prior,s,source,target,world) not in matched:continue
                    other=matched[ra,prior,s,source,target,world]
                    for (arm,K),a in cell.items():
                        b=other[arm,K];k=(seed,left,right,prior,s,source,target,arm,K);v=actor_effects.setdefault(k,collections.Counter());v['maps']+=1;v['hit_gain']+=a[0]>b[0];v['hit_loss']+=a[0]<b[0];v['hit_tie']+=a[0]==b[0];v['coverage_difference_sum']+=a[1]-b[1];v['action_difference_sum']+=a[2]-b[2]
    effect_rows=[dict(zip(('shared_initialization','left_corpus','right_corpus','prior','stream','source','target','arm','budget'),k),**dict(v))for k,v in sorted(actor_effects.items())]
    return {'complete_required':complete,'fitted_acquisition_chains':graph_count,'cost':cost,'distinct_maps':len(resets),'groups':groups,'within_map_contrasts':cc,'paired_initialization_corpus_contrasts':effect_rows}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--partial',action='store_true');p.add_argument('--continued',action='store_true');a=p.parse_args();r=reduce(a.folder,not a.partial,a.continued)
    if a.out.exists():raise FileExistsError(a.out)
    pending=a.out.with_name(a.out.name+'.writing');
    with pending.open('x')as f:json.dump(r,f,indent=2,allow_nan=False);f.write('\n')
    os.link(pending,a.out);pending.unlink()
    print('verified',r['fitted_acquisition_chains'],'chains',r['cost'])
