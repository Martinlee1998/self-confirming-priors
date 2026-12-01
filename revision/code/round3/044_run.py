"""Registered natural-omission experiment. Uses the pinned native server runtime."""
import argparse
import copy
import gzip
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]/"revision_neucom_20261119_round2/compute"))
import eval_selector22 as e
from run_native_blind import Full22, NativeReadOnlyView

S, T = 'collect_stone', 'place_stone'
IMMUTABLE = ('raw', 'one_edge')
MUTABLE = ('N', 'ES')


def save(path, doc):
    with path.open('x') as f:
        json.dump(doc, f, allow_nan=False)


def prior():
    src = HERE.parent/'api_cohort/parsed/pro_2.json'
    doc = json.loads(src.read_text())
    assert doc['provider_model'] == 'deepseek-v4-pro'
    pairs = {(v['from_achievement'],v['to_achievement']): v['prior_probability']
             for v in doc['edge_priors']}
    assert len(pairs) == len(doc['edge_priors']) and not any(b == T for a,b in pairs)
    return src, pairs


def episode(graph, arm, seed, stream, ordinal, mutable, history):
    before = copy.deepcopy(graph)
    env = e.StableEnv(seed=seed)
    try:
        obs = env.reset()
        state = e.reset_fingerprint(env, obs)
        view = NativeReadOnlyView(env)
        assert view.inventory()['stone'] == 0 and not any(view.achievement_counts().values())
        probs = e.TargetProvider(graph, mutable=mutable)
        trace, hits, choices, probes = [], {}, [], []
        used_masks, used_pairs = set(), set()
        us = e.uniform_sequence(seed,stream,0,e.DECISIONS)
        def step(action):
            rec = env.step(action)
            first = [g for g in e.TARGETS if g not in hits and rec[3]['achievements'][g]]
            earlier = tuple(hits)
            for event in first:
                probs.observe_first_hit(event,earlier)
                hits[event] = len(trace)+1
            trace.append([env.action_names[action],first,float(rec[1]),bool(rec[2])])
            return rec
        actor = Full22(view,step,horizon=e.HORIZON)
        for u in us:
            mask = {g:g in hits for g in e.TARGETS}
            mode = 'ES' if mutable and arm=='ES' else 'N'
            selected,probe,candidates,dist = e.choose(probs,mask,float(u),mode,history,
                                        ordinal,used_masks,used_pairs,set())
            if selected is None: break
            if probe is not None: probes.append(probe)
            start = len(trace)
            actor.horizon = min(e.HORIZON,start+e.WINDOW)
            result = actor.execute(selected)
            assert result['native_steps']==len(trace)-start and result['native_steps']<=e.WINDOW
            choices.append(dict(mask=mask,target=selected,start=start,ordinary_distribution=dist,
                      uniform=float(u),probe=probe,candidates=candidates,result=result))
            if actor.done or len(trace)>=e.HORIZON: break
        commit = probs.update() if mutable else None
        credits, signature = (e.update_memory(history,ordinal,probes,hits,before,graph)
                               if mutable and arm=='ES' else ([],None))
        if not mutable: assert graph.to_json()==before.to_json() and not probes
        assert len(trace)<=e.HORIZON and len(choices)<=e.DECISIONS
        assert T not in hits or S in hits and hits[S]<hits[T]
        assert len(trace)==sum(x['result']['native_steps'] for x in choices)
        return dict(seed=seed,stream=stream,arm=arm,mutable=mutable,ordinal=ordinal,
                    reset=state,uniform_digest=e.digest(us),first_hits=hits,trace=trace,
                    decisions=choices,commit=commit,credits=credits,signature=signature,
                    history=copy.deepcopy(history) if mutable and arm=='ES' else None,
                    focal=graph.probability(e.IDX[S],e.IDX[T]),graph_after=graph.to_json() if mutable else None)
    finally:
        if hasattr(env,'close'): env.close()


def run(stream, smoke):
    source,pairs = prior()
    folder = HERE/('smoke' if smoke else 'formal')/str(stream)
    folder.mkdir(parents=True,exist_ok=False)
    begin = time.monotonic()
    controls = {name:e.new_graph(pairs) for name in (*IMMUTABLE,*MUTABLE)}
    controls['one_edge'] = e.new_graph({**pairs,(S,T):.99})
    mask = dict.fromkeys(e.TARGETS,False)
    p = lambda g:e.TargetProvider(g,mutable=False).distribution(mask,0)[e.IDX[T]]
    assert p(controls['raw'])==1/6 and p(controls['one_edge'])==0
    sources = [Path(__file__),HERE/'LOCK.md',source,Path(e.__file__),Path(inspect.getfile(Full22)),
               Path(inspect.getfile(NativeReadOnlyView)),e.GRAPH_SRC,e.FRONTIER_SRC]
    save(folder/'start.json',dict(source_sha={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},
         stream=stream,smoke=smoke,affinity=sorted(os.sched_getaffinity(0)),utc=time.time()))
    hist = {k:{} for k in MUTABLE}
    for phase in ['acquisition','frozen']:
        learn = phase=='acquisition'
        with gzip.open(folder/(phase+'.jsonl.gz'),'xt',compresslevel=3) as f:
            if smoke: seeds=[41329900 if learn else 41329901]
            elif learn: seeds=range(41321000+100*stream,41321064+100*stream)
            else: seeds=range(41324000,41324032)
            for k,seed in enumerate(seeds):
                gate=None
                for a in MUTABLE if learn else (*IMMUTABLE,*MUTABLE):
                    row=episode(controls[a],a,seed,stream,k+1,learn,hist.get(a,{}))
                    g=(row['reset'],row['uniform_digest'])
                    assert gate is None or gate==g
                    gate=g
                    f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                if (k+1)%8==0: print(phase,stream,k+1,flush=True)
        if learn: save(folder/'graphs.json',{k:g.to_json() for k,g in controls.items()})
    save(folder/'complete.json',dict(stream=stream,smoke=smoke,wall=time.monotonic()-begin,utc=time.time()))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('stream',type=int,choices=(0,1))
    cli.add_argument('--smoke',action='store_true')
    cfg=cli.parse_args()
    if not cfg.smoke: assert (HERE/'smoke/0/complete.json').is_file()
    run(cfg.stream,cfg.smoke)
