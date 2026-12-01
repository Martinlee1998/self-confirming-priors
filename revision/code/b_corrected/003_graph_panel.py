"""Nested-budget native graph acquisition and ordinary frozen deployment."""
import argparse, copy, gzip, importlib.util, json, os, sys, time
from pathlib import Path
from teacher import HERE, R2, write_json
import eval_selector22 as e

def by_path(name,path):
    module=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(module);module.loader.exec_module(m);return m
TIMING=by_path('b_c_shared_actors',HERE.parent/'request_timing/run.py')
PRO2=Path(os.environ.get('NATIVE22_PRO2',str(R2.parent/'priors'/'pro_2.json')))
FOCALS=((e.SWORD,e.COW),('collect_stone','place_stone'))

def initialize(prior):
    if prior=='mean':q,soft=e.load_prior()
    else:
        rr=e.read(PRO2)['edge_priors'];q={(r['from_achievement'],r['to_achievement']):r['prior_probability'] for r in rr};soft={(r['from_achievement'],r['to_achievement'])for r in rr if r['edge_type']=='soft_facilitator'};assert not any(t=='place_stone'for s,t in q)
    g=e.new_graph(q);assert abs(g.probability(e.IDX[e.SWORD],e.IDX[e.COW])-.6)<1e-8;return g,soft

def run(args):
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    import script_graph
    script=script_graph if args.actor=='script' else None
    model=TIMING.checkpoint(args.actor,args.stage);orig,soft=initialize(args.prior)
    if args.actor.split('_')[0] in ('archived','enriched512','continued'):assert args.prior=='pro2'
    if not args.smoke:assert args.stage==(0 if script else 4000 if args.actor.startswith('legacy') else 40000 if args.actor.startswith('continued_') else 20000)
    out=HERE/(('graph_smoke' if args.attempt==1 else f'graph_smoke_v{args.attempt}') if args.smoke else 'graph')/args.actor/args.prior
    if args.stream is not None:out=out/f'stream_{args.stream}'
    out.mkdir(parents=True,exist_ok=False)
    streams=([args.stream] if args.stream is not None else range(1 if args.smoke else 4));acq=range(2 if args.smoke else 64);cuts=(1,2) if args.smoke else (16,64);evals=range(42008070,42008072) if args.smoke else range(42140000,42140064)
    chains={(s,a):(copy.deepcopy(orig),{})for s in streams for a in ('N_paired','ES_paired')};snap={};time0=time.monotonic();cnt={'acquisition':0,'evaluation':0,'actions':0};resets={}
    write_json(out/'start.json',{'actor':args.actor,'stage':args.stage,'prior':args.prior,'target_order':e.TARGETS,'streams':list(streams),'cuts':cuts,'evals':list(evals),'K0_shared_by_rules':True,'actor_inputs':'identical public channels for neural actors; script has read-only full game map','algorithm':'paired count commits at same full-window/terminal conditions; script can finish commands early','initial_graph':orig.to_json()})
    with gzip.open(out/'rows.jsonl.gz','xt',compresslevel=2)as fout:
        def execute(jobs):
            if model is not None:rows=e.run_batch(model,[j[1]for j in jobs],soft)
            else:
                rows=[]
                for _,(seed,s,a,ordinal,g,h,phase) in jobs:
                    rows.append(script.execute(g,a,seed,s,ordinal,phase,h))
            for (cut,spec),r in zip(jobs,rows):
                assert r['seed']==spec[0] and resets.setdefault(r['seed'],r['reset_state_sha256'])==r['reset_state_sha256'];assert r['coverage']==len(r['first_hit_steps']) and r['native_steps']==len(r['actions']);assert r['native_steps']<=1024
                if r['phase']!='acquisition':assert r['graph_start']==r['graph_end']
                cnt[r['phase']]+=1;cnt['actions']+=r['native_steps'];fout.write(json.dumps(dict(r,cut=cut,actor=args.actor,prior=args.prior),separators=(',',':'))+'\n')
        for k in acq:
            jobs=[(None,((42008064+k if args.smoke else 42130000+1000*s+k),s,a,k+1,g,h,'acquisition'))for (s,a),(g,h)in chains.items()];execute(jobs)
            if k+1 in cuts:
                for (s,a),(g,h)in chains.items():snap[s,a,k+1]=copy.deepcopy(g)
                print('acq cut',k+1,'seconds',round(time.monotonic()-time0),flush=True)
        for s in streams:snap[s,'initial',0]=copy.deepcopy(orig)
        write_json(out/'frozen_graphs.json',[{'stream':s,'arm':a,'cut':cut,'graph':g.to_json()}for (s,a,cut),g in snap.items()]);fout.flush()
        for (s,a,cut),g in sorted(snap.items()):
            # All five endpoints for one actor/stream use exactly the same evaluation maps and draw stream.
            for start in range(0,len(evals),args.batch):
                jobs=[(cut,(seed,s,a,i+1,copy.deepcopy(g),{},'evaluation')) for i,seed in enumerate(evals[start:start+args.batch],start)];execute(jobs)
            fout.flush();print('eval',s,a,cut,'rows',cnt['evaluation'],'seconds',round(time.monotonic()-time0),flush=True)
    assert cnt['acquisition']==len(acq)*len(chains) and cnt['evaluation']==len(evals)*len(snap)
    write_json(out/'complete.json',dict(cnt,seconds=time.monotonic()-time0,actor=args.actor,prior=args.prior,scheduled_evaluation_maps=len(evals),shared_initial_reference=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('actor');p.add_argument('prior',choices=['mean','pro2']);p.add_argument('--stage',type=int,default=20000);p.add_argument('--smoke',action='store_true');p.add_argument('--attempt',type=int,default=1);p.add_argument('--stream',choices=range(4),type=int);p.add_argument('--batch',type=int,default=32);run(p.parse_args())
