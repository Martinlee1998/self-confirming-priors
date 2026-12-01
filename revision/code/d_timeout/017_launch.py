import argparse
import copy
import json
import os
from pathlib import Path
import time

from engine import ACTORS,ARMS,HERE,STREAMS,load_actor,m,setup,torch,uniform_digests,uniform_set

def prepare(stream,phase,smoke):
    first=(42309000 if smoke else 42310000)+(stream-401)*(400 if smoke else 1000)+(200 if phase=='eval' else 0)
    count=2 if smoke else 40 if phase=='acq' else 100
    used=[];excluded=[]
    for world in range(first,first+count+16):
        try:
            prefix=m.plan_prefix(world); h=m.replay_prefix(world,prefix,ordinal=0)
            try:used.append(dict(world=world,prefix=list(prefix),digest=m.start_digest(h,prefix)))
            finally:h.close()
        except (m.PlannerError,m.HandoffError) as exc:
            if not ((isinstance(exc,m.PlannerError) and str(exc) in ('terminal_or_horizon','no_reachable_goal')) or
                   (isinstance(exc,m.HandoffError) and str(exc) in ('PC-3 prefix continued after terminal','PC-3 replay did not reach a live stepped handoff'))):raise
            excluded.append(dict(world=world,reason=str(exc),kind=type(exc).__name__))
        if len(used)==count:break
    assert len(used)==count
    return dict(stream=stream,phase=phase,first=first,planned_required=count,eligible=used,excluded=excluded)

class Actions:
    def __init__(self,h):self.h=h;self.trace=[]
    def __getattr__(self,k):return getattr(self.h,k)
    def step(self,a):self.trace.append(int(a));return self.h.step(a)

def compare_scalar(model,row,ref,entry):
    prior,actor,stream,world=row['identity'];base=m.BASE[prior]
    tu,au,_=uniform_set(actor,world,stream,row['phase'])
    for i,arm in enumerate(ARMS):
        g=base.v11.GraphState.from_json(row['before'][arm])
        mut=row['phase']=='acq';h=Actions(m.replay_prefix(world,entry['prefix'],ordinal=i))
        assert m.start_digest(h,entry['prefix'])==row['start_digest']
        try:
            x=ref.run_arm(base,model,h,base.v11.TargetProvider(g,mutable=mut),torch.device('cuda'),tu,au,
                ('DTC' if arm.startswith('DTC') else 'N') if mut else 'FROZEN_N',1,
                1000 if arm.endswith('1000') else 100)
        finally:h.close()
        a=row['arms'][arm]
        assert a['actions']==h.trace,(prior,actor,world,arm,'primitive trajectory',len(h.trace))
        for f in ('native_return','R','first_hit_steps','first_hit_order','target_action_counts',
                  'final_achievements','challenges','challenge_actions'):
            assert a[f]==x[f],(prior,actor,world,arm,f)
        assert len(a['windows'])==len(x['windows'])
        for w,v in zip(a['windows'],x['windows']):
            for k in ('target','challenge','actions','timeout','start_mask','end_mask','end_step'):
                assert w[k]==v[k],(prior,actor,world,arm,k)
        assert g.to_json()==row['after'][arm]

def trigger_fixture(ref):
    from engine import frontier,pick
    base=m.BASE['P2'];provider=base.v11.TargetProvider(base._initial_corrupt_graph(),mutable=False)
    mask={t:t=='A' for t in base.TARGETS}; bits=tuple(mask.values())
    ts=ref.Trigger(1);ts.finish(bits,bits,'C',True)
    contenders=frontier(provider.graph,mask,'C',base.TARGETS)
    assert contenders==['B'] and ts.choose(provider,mask,.37,base.TARGETS)==(pick(contenders,.37),True)
    for timeout,chall,old in [(False,False,bits),(True,True,bits),(True,False,(False,)*5)]:
        ts=ref.Trigger(1);ts.finish(old,bits,'C',timeout,chall)
        assert ts.choose(provider,mask,.37,base.TARGETS)[1] is False

def guard_sources():
    ref=m.load('d_reference',HERE/'legacy_scalar.py')
    if m.sha(HERE/'legacy_scalar.py')!=m.read(HERE/'source_lock.json')['historical_scalar']:raise ValueError('scalar changed')
    if m.sha(m.__file__)!=m.read(HERE/'source_lock.json')['matched_engine']:raise ValueError('parent engine changed')
    return ref

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['admit','kat','formal'])
    p.add_argument('--workers',type=int,default=2);p.add_argument('--actor',type=int,choices=ACTORS)
    p.add_argument('--eval-width',type=int,default=6);p.add_argument('--alloc',type=float,default=.12)
    v=p.parse_args();assert 1<=v.workers<=12 and 1<=v.eval_width<=32 and 0<v.alloc<=.20
    setup();ref=guard_sources();smoke=v.mode=='kat'
    if v.mode=='admit':
        out=HERE/'formal';out.mkdir(exist_ok=True);f=out/'bank.json'
        if f.exists():raise FileExistsError(f)
        data=[prepare(s,ph,False) for s in STREAMS for ph in ('acq','eval')]
        assert len(set(e['world'] for a in data for e in a['eligible']))==280
        m.save(f,data);print(json.dumps({'rows':280,'excluded':[len(r['excluded']) for r in data]}));return
    if smoke:
        out=HERE/'kat';out.mkdir(exist_ok=False);streams=(401,)
        data=[prepare(401,'acq',True)]
        trigger_fixture(ref)
    else:
        assert v.actor is not None and m.read(HERE/'kat/passed.json')['passed']
        out=HERE/'formal';data=m.read(out/'bank.json');streams=STREAMS
    bank={(r['stream'],r['phase']):r['eligible'] for r in data}
    pool=m.Pool(v.workers)
    try:
        torch.cuda.set_per_process_memory_fraction(v.alloc)
        for actor in ((ACTORS[0],ACTORS[-2]) if smoke else (v.actor,)):
            croot=out/str(actor)
            croot.mkdir(parents=True,exist_ok=False)
            model,identity=load_actor(actor);m.save(croot/'model.json',identity)
            versions=tuple(p._version for p in model.parameters())
            contexts=[(pr,s) for pr in ('P1','P2') for s in streams]
            graphs={(pr,s):{a:m.BASE[pr]._initial_corrupt_graph().to_json() for a in ARMS} for pr,s in contexts}
            count=0;clock=time.monotonic()
            for phase in (('acq',) if smoke else ('acq','eval')):
                width=1 if phase=='acq' else v.eval_width
                total=len(bank[streams[0],phase])
                if phase=='eval':m.save(croot/'frozen.json',{f'{pr}_{s}':graphs[pr,s] for pr,s in contexts})
                for idx in range(0,total,width):
                    tasks=[];starts={}
                    for pr,s in contexts:
                        for entry in bank[s,phase][idx:idx+width]:
                            tasks.append((pr,actor,s,phase,entry,graphs[pr,s],{}));starts[entry['world']]=entry
                    rows,timing=pool.batch(model,tasks)
                    for row in rows:
                        pr,_,s,world=row['identity'];assert row['before']==graphs[pr,s]
                        if phase=='acq':graphs[pr,s]=row['after']
                        else:assert row['before']==row['after'] and all(not a['updates'] and not a['challenges'] for a in row['arms'].values())
                        row['schema']='dtc-independent-v1';row['uniform_digests']=uniform_digests(actor,world,s,phase)
                        if smoke:compare_scalar(model,row,ref,starts[world])
                        m.save(croot/f'{pr}_{s}'/f'{phase}_{world}.json',row);count+=len(ARMS)
                    assert versions==tuple(p._version for p in model.parameters())
                    print(json.dumps(dict(actor=actor,phase=phase,idx=idx,physical=count,**timing)),flush=True)
            m.save(croot/'complete.json',dict(actor=actor,model=identity,physical=count,wall=time.monotonic()-clock))
            assert count==(16 if smoke else 2240)
            del model;torch.cuda.empty_cache()
    finally:pool.close()
    if smoke:
        m.save(out/'passed.json',dict(passed=True,physical_batched=32,independent_scalar=32,
               actors=[ACTORS[0],ACTORS[-2]],window=[100,1000],verified=['primitive_actions','first_hits','windows','reward','graph_counts','positive_and_negative_trigger_fixture']))

if __name__=='__main__':main()
