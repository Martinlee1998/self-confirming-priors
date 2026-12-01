"""New scripted full22 native controller; not neural ES or formal Q0."""
import sys,json,random,time,hashlib
from pathlib import Path
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
sys.path.insert(0,str(ROOT/'revision_neucom_20261117/experiments/real_priors'))
from planner_feasibility import NativeReadOnlyView,DeterministicMechanicsPlanner,PlannerError,crafter
from downstream_sensitivity import original_methods,graph,candidates
from experiments.alpagd_rl.formal_20260810.q0_state_bank.planner import COLLECT_TARGET_MATERIAL,PLACE_RECIPE,TARGET_OBJECT

def save(n,v):(OUT/n).write_text(json.dumps(v,indent=2)+'\n')
def append(n,v):
    with (OUT/n).open('a') as f:f.write(json.dumps(v)+'\n')

class Full22(DeterministicMechanicsPlanner):
    def execute(self,target):
        before=len(self.actions);err=None
        try:
            if target=='wake_up':
                while self.view.inventory()['energy']>=9:self._act('noop')
                self._act('sleep')
                while not self.view.achievement_counts()[target]:self._act('noop')
            elif target.startswith('make_'):self._ensure_tool(target[5:])
            elif target in PLACE_RECIPE:
                for item,amount in PLACE_RECIPE[target][0].items():self._ensure_inventory(item,amount)
                self._place(target)
            elif target in COLLECT_TARGET_MATERIAL:
                if target in ('collect_drink','collect_sapling'):
                    if target=='collect_sapling':self._collect_sapling()
                    else:self._collect('water')
                else:self._ensure_inventory(target[8:],int(self.view.inventory().get(target[8:],0))+1)
            elif target in TARGET_OBJECT:
                if target=='eat_plant' and not any(self.view.cell((x,y))[1]=='Plant' for x in range(self.view.world_area()[0]) for y in range(self.view.world_area()[1])):
                    self._ensure_inventory('sapling',1);self._place('place_plant')
                self._attack(TARGET_OBJECT[target])
            else:raise PlannerError('unsupported_target')
        except (PlannerError,RecursionError) as exc:err=str(exc)
        return {'target':target,'success':bool(self.view.achievement_counts()[target]),'failure':err,'native_steps':len(self.actions)-before,'response':'success' if self.view.achievement_counts()[target] else 'bounded_failure'}

def select(ns,es,p,mask,arm,rng,used_masks,used_pairs,soft):
    # No world, inventory, recipe, controller, reference, or feasibility argument.
    uniform=rng.random()
    if arm=='ES':
        cs=es['_frontier_candidates'](p,mask,{},1,used_masks,used_pairs)
        if cs:
            best=max(c['decision_impact'] for c in cs);cs=sorted([c for c in cs if abs(c['decision_impact']-best)<1e-12],key=lambda c:c['pair_key'])
            c=cs[min(int(uniform*len(cs)),len(cs)-1)];used_masks.add(c['mask']);used_pairs.add(c['pair_key']);return c['probe_target'],c
    elif arm in ('soft_probe','blind_probe') and len(used_pairs)<2:
        nodes=ns['TARGETS'];cs=[]
        for j,b in enumerate(nodes):
            if mask[b] or b in used_pairs:continue
            blockers=[a for i,a in enumerate(nodes) if a!=b and not mask[a] and p.graph.probability(i,j)>.5]
            if blockers and (arm=='blind_probe' or all((a,b) in soft for a in blockers)):cs.append(b)
        if cs:
            t=sorted(cs)[min(int(uniform*len(cs)),len(cs)-1)];used_pairs.add(t);return t,{'probe_target':t,'rule':arm,'candidate_targets':sorted(cs)}
    return p.select(mask,0,uniform),None

def episode(ns,es,g,soft,arm,seed,choice_seed,mutable):
    nodes=ns['TARGETS'];env=crafter.Env(seed=seed);obs=env.reset();view=NativeReadOnlyView(env);trace=[];hits=[];counts=view.achievement_counts();decisions=[]
    def step(a):
        nonlocal counts
        result=env.step(a);after=result[3]['achievements'];new=[n for n in nodes if counts[n]==0 and after[n]>0]
        trace.append({'step':len(trace)+1,'action':env.action_names[a],'first_hits':new,'inventory':dict(result[3]['inventory']),'done':bool(result[2])})
        hits.append(new);counts=dict(after);return result
    p=ns['TargetProvider'](g,mutable=mutable);rng=random.Random(choice_seed);used_masks=set();used_pairs=set()
    controller=Full22(view,step,horizon=1024)
    for decision in range(24):
        mask={n:bool(counts[n]) for n in nodes};t,probe=select(ns,es,p,mask,arm,rng,used_masks,used_pairs,soft)
        if t is None:break
        controller.horizon=min(1024,len(controller.actions)+192)
        r=controller.execute(t);decisions.append({'mask':mask,'selected':t,'probe':probe,'response':r})
        if controller.done or len(trace)>=1024:break
    if mutable:
        earlier=[]
        for batch in hits:
            for n in batch:p.observe_first_hit(n,tuple(earlier))
            earlier.extend(batch)
        update=p.update()
    else:update=None
    return {'seed':seed,'choice_seed':choice_seed,'initial_rgb_sha256':hashlib.sha256(obs.tobytes()).hexdigest(),'decisions':decisions,'trace':trace,'counts':counts,'update':update,'graph':g.to_json()}

def main():
    nodes=json.loads((ROOT/'experiments/alpagd_rl/reference/alpagd_reference_graph_crafter_v1.json').read_text())['nodes']
    ns,es=original_methods(nodes);qs=[];typed=[]
    for i in (1,2,3):
        raw=json.loads((ROOT/f'results/alpagd_g7_prompt_schema_repair_capture_v1/parsed_outputs/repair_prior_{i}.json').read_text());qs.append({(e['from_achievement'],e['to_achievement']):e['prior_probability'] for e in raw['edge_priors']});typed.append({(e['from_achievement'],e['to_achievement']) for e in raw['edge_priors'] if e['edge_type']=='soft_facilitator'})
    q={(a,b):sum(v.get((a,b),.01) for v in qs)/3 for a in nodes for b in nodes if a!=b};soft=set.intersection(*typed)
    save('protocol.json',{'train_seeds':{s:list(range(26000001+s*1000,26000009+s*1000)) for s in (0,1)},'eval_seeds':list(range(26010001,26010005)),'arms':['N','ES','soft_probe','blind_probe'],'budget':1024,'command_budget':192,'max_decisions':24,'controller':'new Full22 scripted dependency acquisition using read-only privileged full-world native view; not neural','scheduler_inputs':'graph, raw achieved mask, historical proposal types, RNG only','soft_definition':'intersection of soft_facilitator labels in three fixed historical proposals','seed_selection':'consecutive preregistered, no replacement','no_reference_scoring':True})
    start=time.time();summary=[];sensitivity=[]
    for stream in (0,1):
        for arm in ('N','ES','soft_probe','blind_probe'):
            g=graph(ns,q);sg=[graph(ns,v) for v in qs]
            for k in range(8):
                row=episode(ns,es,g,soft,arm,26000001+stream*1000+k,26020001+stream*1000+k,True)
                for index,hg in enumerate(sg):
                    hp=ns['TargetProvider'](hg,mutable=True);earlier=[]
                    for tr in row['trace']:
                        for n in tr['first_hits']:hp.observe_first_hit(n,tuple(earlier))
                        earlier.extend(tr['first_hits'])
                    hp.update()
                append('acquisition.jsonl',dict(row,stream=stream,arm=arm));print('train',stream,arm,k,len(row['trace']),sum(bool(v) for v in row['counts'].values()),flush=True)
            summary.append({'stream':stream,'arm':arm,'graph':g.to_json()});sensitivity.append({'stream':stream,'arm':arm,'scope':'fixed-trace historical-proposal posterior sensitivity, not independent acquisition','graphs':[v.to_json() for v in sg]})
            for k in range(4):
                row=episode(ns,es,g,soft,'N',26010001+k,26030001+k,False);append('evaluation.jsonl',dict(row,stream=stream,arm=arm))
    save('frozen_graphs.json',summary);save('historical_trace_sensitivity.json',sensitivity);save('completion.json',{'elapsed':time.time()-start,'acquisition_episodes':64,'evaluation_episodes':32})
if __name__=='__main__':main()
