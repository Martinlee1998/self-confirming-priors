"""Small predeclared native-action feasibility check using existing Q0 planner.

Forced target orders, full-world privileged read-only view; not a neural agent.
"""
import hashlib
import json
import sys
from pathlib import Path
import time
import ruamel.yaml as yaml
yaml.safe_load=lambda text:yaml.YAML(typ='safe',pure=True).load(text)
import crafter
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(OUT))
from experiments.alpagd_rl.formal_20260810.q0_state_bank.planner import DeterministicMechanicsPlanner,PlannerError,PinnedCrafterMechanicsView
from downstream_sensitivity import original_methods,graph

class NativeReadOnlyView:
    def __init__(self,env):self.env=env
    def player_position(self):return tuple(map(int,self.env._player.pos))
    def player_facing(self):return tuple(map(int,self.env._player.facing))
    def inventory(self):return dict(self.env._player.inventory)
    def achievement_counts(self):return dict(self.env._player.achievements)
    def world_area(self):return tuple(self.env._world.area)
    def cell(self,position):
        material,obj=self.env._world[position]
        return material,None if obj is None else type(obj).__name__

def save(name,value):(OUT/name).write_text(json.dumps(value,indent=2)+'\n')
def main():
    manifest={'seeds':list(range(1661001,1661005)),'episode_budget':1024,
              'orders':[['eat_cow','make_iron_sword'],['make_iron_sword','eat_cow']],
              'world_interventions':False,'graph_updates':'original pair-order Beta updates after episode on actual hit events',
              'scope':'forced counterfactual target order, existing Q0 script, full-world privileged read-only interface; no neural controller',
              'formal_Q0_qualified':False,'native_source_fingerprint':PinnedCrafterMechanicsView.source_fingerprint()}
    save('planner_feasibility_manifest.json',manifest)
    nodes=json.loads((ROOT/'experiments/alpagd_rl/reference/alpagd_reference_graph_crafter_v1.json').read_text())['nodes']
    qs=[]
    for i in (1,2,3):
        p=json.loads((ROOT/f'results/alpagd_g7_prompt_schema_repair_capture_v1/parsed_outputs/repair_prior_{i}.json').read_text())
        qs.append({(e['from_achievement'],e['to_achievement']):e['prior_probability'] for e in p['edge_priors']})
    qs.append({(a,b):sum(q.get((a,b),.01) for q in qs)/3 for a in nodes for b in nodes if a!=b})
    ns,_=original_methods(nodes);rows=[]
    for seed in manifest['seeds']:
        for order in manifest['orders']:
            env=crafter.Env(seed=seed);obs=env.reset();view=NativeReadOnlyView(env);trace=[];hits=[];counts=view.achievement_counts();goals=[]
            def step(action):
                nonlocal counts
                result=env.step(action);after=result[3]['achievements'];new=[n for n in nodes if after[n]>counts[n]]
                trace.append({'step':len(trace)+1,'action':env.action_names[action],'new_hits':new,
                              'inventory':result[3]['inventory'],'position':list(map(int,result[3]['player_pos'])),'done':bool(result[2])})
                for n in new:
                    if counts[n]==0:hits.append({'step':len(trace),'achievement':n})
                counts=dict(after);return result
            planner=DeterministicMechanicsPlanner(view,step,horizon=1024)
            for goal in order:
                before=len(trace);failure=None
                try:
                    if goal=='make_iron_sword':planner._ensure_tool('iron_sword')
                    else:planner._attack('Cow')
                except (PlannerError,RecursionError) as exc:failure=str(exc)
                goals.append({'goal':goal,'steps':len(trace)-before,'success':bool(counts[goal]),'failure':failure})
                if planner.done or len(trace)>=1024:break
            updates=[]
            for label,q in zip(('proposal1','proposal2','proposal3','mean3'),qs):
                g=graph(ns,q);p=ns['TargetProvider'](g,mutable=True);earlier=[]
                # Tied hits are supplied together without inventing a within-step order.
                for s in sorted({h['step'] for h in hits}):
                    batch=[h['achievement'] for h in hits if h['step']==s]
                    for n in batch:p.observe_first_hit(n,tuple(earlier))
                    earlier.extend(batch)
                audit=p.update();i=nodes.index('make_iron_sword');j=nodes.index('eat_cow')
                updates.append({'proposal':label,'prior':q.get(('make_iron_sword','eat_cow'),.01),'posterior':g.probability(i,j),'update':audit})
            row={'seed':seed,'forced_order':order,'initial_rgb_sha256':hashlib.sha256(obs.tobytes()).hexdigest(),
                 'goals':goals,'steps':len(trace),'first_hits':hits,'final_counts':counts,'trace':trace,'actual_beta_updates':updates}
            rows.append(row)
            with (OUT/'planner_feasibility_rows.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(seed,order,len(trace),goals,flush=True)
    save('planner_feasibility_summary.json',{'manifest':manifest,'rows':[dict(r,trace=None) for r in rows]})
if __name__=='__main__':main()
