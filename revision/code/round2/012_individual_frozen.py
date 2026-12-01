"""Registered single-soft-edge encoding intervention; frozen, NOT learning repair."""
import argparse,copy,json,os,time
from pathlib import Path
import numpy as np
import torch
import eval_selector22 as e

ROOT=e.HERE/'individual_frozen'
SEEDS=tuple(range(41106000,41106024))

def priors():
    answer=[]
    for index,path in enumerate(e.PRIOR_PATHS,1):
        entries=e.read(path)['edge_priors']
        values={(x['from_achievement'],x['to_achievement']):float(x['prior_probability']) for x in entries}
        soft={(x['from_achievement'],x['to_achievement']) for x in entries if x['edge_type']=='soft_facilitator'}
        assert (e.SWORD,e.COW) in soft
        q={(a,b):values.get((a,b),.01) for a in e.TARGETS for b in e.TARGETS if a!=b}
        assert len(q)==462
        cut=dict(q)
        if q[e.SWORD,e.COW]>.5:cut[e.SWORD,e.COW]=.5
        assert all(q[k]==cut[k] for k in q if k!=(e.SWORD,e.COW))
        answer.append((index,q,cut))
    assert [q[e.SWORD,e.COW] for _,q,_ in answer]==[.6,.4,.8]
    return answer

def metadata(g):
    p=e.probabilities(g);mask={n:False for n in e.TARGETS}
    distribution=e.TargetProvider(g,mutable=False).distribution(mask,0)
    return {'p_sword_cow':float(p[e.IDX[e.SWORD],e.IDX[e.COW]]),'cow_blockers':[n for n in e.TARGETS if n!=e.COW and p[e.IDX[n],e.IDX[e.COW]]>.5],
            'initial_cow_eligible':distribution[e.IDX[e.COW]]>0,'initial_target_distribution':dict(zip(e.TARGETS,distribution)),
            'graph':g.to_json()}

def tests():
    ROOT.mkdir(exist_ok=True)
    assert not (ROOT/'protocol.lock.json').exists(),'Do not replace registered protocol'
    assert not set(SEEDS)&set(e.TRAIN+e.DEV+e.EVAL+e.ACQ[0]+e.ACQ[1]+e.SMOKE)
    data=[]
    for index,q,cut in priors():
        for mode,values in [('raw',q),('focal_nonblocking',cut)]:
            g=e.new_graph(values);before=copy.deepcopy(g.to_json());provider=e.TargetProvider(g,mutable=False)
            provider.observe_first_hit(e.COW,(e.SWORD,));provider.update()
            assert g.to_json()==before
            data.append({'proposal':index,'control':mode,**metadata(g)})
        if q[e.SWORD,e.COW]<=.5:assert e.new_graph(q).to_json()==e.new_graph(cut).to_json()
    sources=[Path(__file__),e.HERE/'neural22.py',Path(e.__file__),e.GRAPH_SRC,e.FRONTIER_SRC]+e.PRIOR_PATHS
    protocol={'scope':'single unanimous-soft focal edge encoded as mandatory: frozen neural consequence; not repair or necessity',
              'fits':e.FITS,'seeds':SEEDS,'maps':24,'episodes':288,'streams':0,'acquisition':False,'graph_updates':False,'optimizer_steps':0,
              'controls':['raw','focal_nonblocking'],'intervention':'only sword->cow if original p>.5 set p=.50, mass10; inactive .40 bit unchanged; all461 other edges unchanged',
              'caps':[1024,192,24],'batch':48,'selector':'ordinary frozen original provider','actor':'float32softmax inverseCDF common map uniforms kind1 stream0',
              'stable_native_reset':True,'graphs':data,'sources':{str(p):e.sha(p) for p in sources},
              'checkpoints':{str(f):e.sha(e.HERE/f'controller_{f}/checkpoint.pt') for f in e.FITS}}
    e.save(ROOT/'protocol.lock.json',protocol)
    e.save(ROOT/'tests.json',{'passed':True,'native_actions':0,'no_write_frozen_provider':True,'all461otheredges_unchanged':True,'inactive_point40_graph_equal':True,'seed_disjoint':True})

def trace(row):
    return {k:row[k] for k in ('reset_state_sha256','reset_rgb_sha256','primitive_uniform_sha256','decision_uniform_sha256','actions','first_hit_steps','decisions','stop_reason','coverage','graph_start','graph_end')}

def run(fit):
    assert e.read(ROOT/'tests.json')['passed']
    protocol=e.read(ROOT/'protocol.lock.json')
    assert protocol['sources'][str(Path(__file__))]==e.sha(__file__)
    assert protocol['sources'][str(Path(e.__file__))]==e.sha(e.__file__)
    assert protocol['checkpoints'][str(fit)]==e.sha(e.HERE/f'controller_{fit}/checkpoint.pt')
    os.sched_setaffinity(0,{0,1} if fit==e.FITS[0] else {2,3})
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.cuda.set_per_process_memory_fraction(.30)
    out=ROOT/f'fit_{fit}';out.mkdir(exist_ok=False)
    cp=torch.load(e.HERE/f'controller_{fit}/checkpoint.pt',map_location='cpu',weights_only=False)
    assert cp['completed_updates']==4000 and cp['seed']==fit
    model=e.make_model().cuda().eval();model.load_state_dict(cp['model']);del cp
    _,soft=e.load_prior();start=time.time();summary=[];reset_hashes={}
    from audit_selector22 import verify_row
    for proposal,q,cut in priors():
        raw,ablated=e.new_graph(q),e.new_graph(cut)
        raw_hash=e.sha(e.PRIOR_PATHS[proposal-1]);initial=[copy.deepcopy(g.to_json()) for g in (raw,ablated)]
        specs=[(seed,0,mode,k+1,g,{},'frozen') for mode,g in [('raw',raw),('focal_nonblocking',ablated)] for k,seed in enumerate(SEEDS)]
        rows=e.run_batch(model,specs,soft)
        assert len(rows)==48 and raw.to_json()==initial[0] and ablated.to_json()==initial[1]
        for row in rows:
            verify_row(row)
            assert reset_hashes.setdefault(row['seed'],row['reset_state_sha256'])==row['reset_state_sha256']
            e.append(out/f'proposal_{proposal}.jsonl',dict(row,fit=fit,proposal=proposal,original_prior_sha256=raw_hash))
        if q[e.SWORD,e.COW]<=.5:
            assert all(trace(a)==trace(b) for a,b in zip(rows[:24],rows[24:])),'Zero-dose trajectories must be bit-identical'
        for mode,g,group in [('raw',raw,rows[:24]),('focal_nonblocking',ablated,rows[24:])]:
            summary.append({'fit':fit,'proposal':proposal,'control':mode,'maps':24,'cow_hits':sum(e.COW in r['first_hit_steps'] for r in group),
                            'cow_selected_maps':sum(any(d['target']==e.COW for d in r['decisions']) for r in group),
                            'cow_selected_commands':sum(sum(d['target']==e.COW for d in r['decisions']) for r in group),
                            'cow_before_sword':sum(r['cow_before_sword'] for r in group),'cow_without_sword':sum(r['cow_without_sword'] for r in group),
                            'mean_coverage':sum(r['coverage'] for r in group)/24,'all22_counts':{n:sum(n in r['first_hit_steps'] for r in group) for n in e.TARGETS},
                            'native_steps':sum(r['native_steps'] for r in group),'mean_native_steps':sum(r['native_steps'] for r in group)/24,
                            'condition':metadata(g),'initial_graph_unchanged':True})
        print(json.dumps({'fit':fit,'proposal':proposal,'complete':True,'steps':sum(r['native_steps'] for r in rows),'seconds':time.time()-start}),flush=True)
    e.save(out/'summary.json',{'fit':fit,'episodes':144,'rows':summary,'zero_dose_point40_exact_traces':True,'seconds':time.time()-start,'reset_hashes':reset_hashes,
                                'raw_sha256':{p.name:e.sha(p) for p in out.glob('proposal_*.jsonl')}})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['tests','run']);p.add_argument('--fit',type=int)
    args=p.parse_args()
    if args.mode=='tests':tests()
    else:
        assert args.fit in e.FITS;run(args.fit)
