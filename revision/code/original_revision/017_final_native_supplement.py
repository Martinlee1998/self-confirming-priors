"""Fixed fallback: order-informed versus reverse exposure, never autonomous ES."""
import sys,json,hashlib
from pathlib import Path
import time
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT))
from planner_feasibility import NativeReadOnlyView,DeterministicMechanicsPlanner,PlannerError,crafter,ROOT
from downstream_sensitivity import original_methods,graph,candidates
from natural_reset import run as frozen_run

def save(name,v):(OUT/name).write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8')
def append(name,v):
    with (OUT/name).open('a',encoding='utf-8') as f:f.write(json.dumps(v)+'\n')

def main():
    nodes=json.loads((ROOT/'experiments/alpagd_rl/reference/alpagd_reference_graph_crafter_v1.json').read_text())['nodes']
    ns,es=original_methods(nodes);qs=[]
    for i in (1,2,3):
        raw=json.loads((ROOT/f'results/alpagd_g7_prompt_schema_repair_capture_v1/parsed_outputs/repair_prior_{i}.json').read_text())
        qs.append({(e['from_achievement'],e['to_achievement']):e['prior_probability'] for e in raw['edge_priors']})
    q={(a,b):sum(v.get((a,b),.01) for v in qs)/3 for a in nodes for b in nodes if a!=b}
    g=graph(ns,q);provider=ns['TargetProvider'](g,mutable=True);zero={n:False for n in nodes}
    preflight={'initial_distribution':dict(zip(nodes,provider.distribution(zero,0))),
               'initial_original_ES_candidates':candidates(es,provider,zero),
               'dispatch_gap':'Original Q0 run rejects wake_up; crafting/placement dispatch does not recursively build absent prerequisites. No new autonomous22 adapter implemented.',
               'selected_fallback':'X_order_informed versus reverse_exposure; not N versus ES'}
    test=crafter.Env(seed=1661999);test.reset()
    try:DeterministicMechanicsPlanner(NativeReadOnlyView(test),test.step,horizon=1).run('wake_up')
    except ValueError as exc:preflight['actual_wake_up_interface_failure']=str(exc)
    save('final_native_interface_preflight.json',preflight)
    graphs={};summary=[];start=time.time()
    edge=ns['_edge_index'](nodes.index('make_iron_sword'),nodes.index('eat_cow'))
    for stream in (0,1):
        for arm,order in [('X_order_informed',('eat_cow','make_iron_sword')),('reverse_exposure',('make_iron_sword','eat_cow'))]:
            g=graph(ns,q);p=ns['TargetProvider'](g,mutable=True);worlds=[]
            for seed in range(1662001+stream*1000,1662017+stream*1000):
                env=crafter.Env(seed=seed);obs=env.reset();view=NativeReadOnlyView(env);counts=view.achievement_counts();trace=[];hits=[]
                def step(a):
                    nonlocal counts
                    result=env.step(a);after=result[3]['achievements'];batch=[n for n in nodes if counts[n]==0 and after[n]>0]
                    trace.append({'step':len(trace)+1,'action':env.action_names[a],'new_first_hits':batch,
                                  'inventory':result[3]['inventory'],'done':bool(result[2])})
                    for n in batch:hits.append({'step':len(trace),'achievement':n})
                    counts=dict(after);return result
                planner=DeterministicMechanicsPlanner(view,step,horizon=1024);goals=[]
                for goal in order:
                    failure=None
                    try:
                        if goal=='eat_cow':planner._attack('Cow')
                        else:planner._ensure_tool('iron_sword')
                    except (PlannerError,RecursionError) as exc:failure=str(exc)
                    goals.append({'goal':goal,'success':bool(counts[goal]),'failure':failure})
                    if planner.done or len(trace)>=1024:break
                before=g.alpha[edge]/(g.alpha[edge]+g.beta[edge]);earlier=[]
                for s in sorted({h['step'] for h in hits}):
                    batch=[h['achievement'] for h in hits if h['step']==s]
                    for n in batch:p.observe_first_hit(n,tuple(earlier))
                    earlier.extend(batch)
                update=p.update();after=g.alpha[edge]/(g.alpha[edge]+g.beta[edge])
                row={'stream':stream,'arm':arm,'seed':seed,'initial_rgb_sha256':hashlib.sha256(obs.tobytes()).hexdigest(),
                     'goals':goals,'steps':len(trace),'first_hits':hits,'edge_before':before,'edge_after':after,
                     'threshold_crossed':(before>.5)!=(after>.5),'update':update,'graph_after':g.to_json(),'trace':trace}
                append('final_native_acquisition.jsonl',row);worlds.append(dict(row,trace=None,graph_after=None))
            graphs[(stream,arm)]=g
            summary.append({'stream':stream,'arm':arm,'worlds':worlds,'frozen_graph':g.to_json()})
            print('acquired',stream,arm,'p',g.alpha[edge]/(g.alpha[edge]+g.beta[edge]),'elapsed',round(time.time()-start,1),flush=True)
    save('final_native_frozen_graphs.json',summary)
    evaluations=[]
    for (stream,arm),g in graphs.items():
        frozenq={(a,b):g.probability(i,j) for i,a in enumerate(nodes) for j,b in enumerate(nodes) if i!=j}
        for seed in range(1664001,1664009):
            result=frozen_run(ns,frozenq,seed)
            row={'stream':stream,'arm':arm,'phase':'frozen_evaluation','result':result}
            append('final_native_evaluation.jsonl',row);evaluations.append(row)
        print('evaluated',stream,arm,flush=True)
    save('final_native_summary.json',{'acquisition':summary,'evaluations':evaluations,'elapsed_seconds':time.time()-start,
          'scope':'forced order-informed versus reverse exposure; frozen local-script transfer check; not autonomous N/ES or PPO'})
if __name__=='__main__':main()
