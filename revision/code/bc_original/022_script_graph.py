"""Existing Full22 controller with the neural panel's buffered first-hit estimator."""
import copy,json
from teacher import R2, Full22, NativeReadOnlyView, TARGETS
import eval_selector22 as e

def commits(length,terminal,decision_cap):
    if terminal:return ['terminal']
    result=['window'] if length==e.WINDOW else []
    if decision_cap:result.append('terminal')
    return result

def check_archive():
    n=0;counts={};src=R2/'selector22_formal/acquisition.jsonl'
    with src.open()as f:
        for line in f:
            r=json.loads(line)
            if r['arm'] not in ('N_paired','ES_paired','type_paired'):continue
            g=e.GraphState.from_json(r['graph_start']);provider=e.TargetProvider(g,mutable=True);hits=r['first_hit_steps'];expected=[];seen=[]
            for idx,d in enumerate(r['decisions']):
                a,b=d['start_step'],d['end_step'];length=b-a
                for t in sorted({v for v in hits.values()if a<v<=b}):
                    new=[k for k in TARGETS if hits.get(k)==t]
                    for k in new:provider.observe_first_hit(k,tuple(seen))
                    seen.extend(new)
                last=idx+1==len(r['decisions']);dc=last and r['stop_reason']=='decision_cap';term=last and not dc
                for reason in commits(length,term,dc):expected.append(dict(provider.update(),step=b,trigger=reason))
            assert expected==r['paired_commits'] and g.to_json()==r['graph_end'];n+=1
            for c in expected:counts[c['trigger']]=counts.get(c['trigger'],0)+1
    assert n==192;return {'actual_neural_worlds':n,'matched_commit_events':counts,'all_final_graphs_match':True,'both_at_boundary':commits(192,False,True)==['window','terminal']}

def execute(graph,arm,seed,stream,ordinal,phase,history):
    mutable=phase=='acquisition';before=copy.deepcopy(graph);env=e.StableEnv(seed=seed);obs=env.reset();reset=e.reset_fingerprint(env,obs);provider=e.TargetProvider(graph,mutable=mutable);au=e.uniform_sequence(seed,stream,1,e.HORIZON);du=e.uniform_sequence(seed,stream,0,e.DECISIONS)
    actions=[];hits={};choices=[];probes=[];log=[];usedm=set();usedp=set();native_return=0.;term=False;reason=None
    def step(a):
        nonlocal native_return,term
        rec=env.step(int(a));actions.append(int(a));term=bool(rec[2]);native_return+=float(rec[1]);new=[k for k in e.TARGETS if k not in hits and rec[3]['achievements'][k]>0];earlier=tuple(hits)
        for k in new:provider.observe_first_hit(k,earlier);hits[k]=len(actions)
        return rec
    ctrl=Full22(NativeReadOnlyView(env),step,horizon=e.HORIZON)
    for i,u in enumerate(du):
        mask={k:k in hits for k in e.TARGETS};mode='ES' if mutable and arm=='ES_paired' else 'N'
        t,probe,candidates,dist=e.choose(provider,mask,float(u),mode,history,ordinal,usedm,usedp,set())
        if t is None:reason='all_achievements';break
        if probe is not None:probes.append(probe)
        start=len(actions);ctrl.horizon=min(e.HORIZON,start+e.WINDOW);answer=ctrl.execute(t);end=len(actions);length=end-start;assert length==answer['native_steps'] and 0<=length<=e.WINDOW
        terminal=term or end==e.HORIZON or len(hits)==len(e.TARGETS);dc=i+1==e.DECISIONS
        for trig in commits(length,terminal,dc):
            if mutable:log.append(dict(provider.update(),step=end,trigger=trig))
        choices.append({'start_step':start,'end_step':end,'target':t,'target_hit':t in hits and hits[t]>start,'mask':mask,'probe':probe,'candidates':candidates,'ordinary_support':[k for k,v in zip(e.TARGETS,dist)if v>0],'target_uniform':float(u),'script_response':answer})
        if terminal or dc:
            reason='native_terminal' if term else 'world_action_cap' if end==e.HORIZON else 'all_achievements' if len(hits)==len(e.TARGETS) else 'decision_cap';break
    if mutable and not log:log.append(dict(provider.update(),step=len(actions),trigger='terminal'))
    credits,movement=(e.update_memory(history,ordinal,probes,hits,before,graph)if mutable and arm=='ES_paired' else ([],None));assert reason
    if not mutable:assert graph.to_json()==before.to_json() and not log
    if hasattr(env,'close'):env.close()
    return {'phase':phase,'arm':arm,'seed':seed,'stream':stream,'ordinal':ordinal,'reset_state_sha256':reset,'decision_uniform_sha256':e.digest(du),'primitive_uniform_sha256':e.digest(au),'script_deterministic':True,'actions':actions,'first_hit_steps':hits,'decisions':choices,'paired_commits':log,'ES_pair_credits':credits,'ES_signature_movement':movement,'ES_history':copy.deepcopy(history),'stop_reason':reason,'native_steps':len(actions),'coverage':len(hits),'native_return':native_return,'graph_start':before.to_json(),'graph_end':graph.to_json()}

if __name__=='__main__':
    from teacher import HERE,write_json
    receipt=check_archive();print(receipt,flush=True);write_json(HERE/'commit_kat.json',receipt)
