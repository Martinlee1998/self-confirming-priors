"""New world-bank streams with unchanged historical v13/v15 ES trajectories."""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import numpy as np

SCHEMA='neucom-additional-historical-es-seeds/v1'
CONTROLLERS=(2026081911,2026081912,2026081913,2026081914)
STREAMS=(171,172,173,174)
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
def load(prior):
    root=Path('${ORIGINAL_EXPERIMENTS_ROOT}')
    folder,file=('pc3_v13_evidence_seeking_20260827','run_evidence_seeking.py') if prior=='P2' else ('pc3_v15_p1_evidence_seeking_20260828','run_p1_evidence_seeking.py')
    spec=importlib.util.spec_from_file_location('historical_es_'+prior,root/folder/'src'/file)
    base=importlib.util.module_from_spec(spec);sys.modules[spec.name]=base;spec.loader.exec_module(base)
    return base
def worlds(prior,stream,phase,smoke):
    start=(19900001 if smoke else 19000001 if prior=='P1' else 19100001)+(stream-171)*1000+(100 if phase=='evaluate' else 0)
    return list(range(start,start+(1 if smoke else 100 if phase=='evaluate' else 40)))
def repair(base,graph,prior):
    deleted,inserted=base.v11.CORRUPTIONS[prior]
    edges=[]
    for kind,items in [('deleted',[deleted]),('inserted',[inserted])]:
        for edge in items:
            source,target=edge
            p=graph.probability(base.TARGETS.index(source),base.TARGETS.index(target))
            edges.append({'edge':list(edge),'kind':kind,'p':p,'corrected':p>.5 if kind=='deleted' else p<=.5})
    n=sum(e['corrected'] for e in edges)
    return {'status':'full' if n==len(edges) else 'partial' if n else 'none','corrected':n,'total':len(edges),'edges':edges}
def main():
    p=argparse.ArgumentParser();p.add_argument('--prior',choices=['P1','P2'],required=True)
    p.add_argument('--controller',type=int,choices=CONTROLLERS,required=True);p.add_argument('--stream',type=int,choices=STREAMS,required=True)
    p.add_argument('--phase',choices=['acquire','evaluate'],required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--smoke',action='store_true');a=p.parse_args()
    import torch
    torch.set_num_threads(1)
    if a.device=='cuda':torch.cuda.set_per_process_memory_fraction(.30)
    base=load(a.prior)
    assert base.TARGET_WINDOW==1000 and base.HORIZON==10000
    from experiments.alpagd_rl.formal_20260810.pc3_long_horizon.handoff import open_arm_handoffs,HandoffError
    from experiments.alpagd_rl.formal_20260810.q0_state_bank.planner import PlannerError
    device=torch.device(a.device)
    checkpoint=base._checkpoint(a.controller)
    model=base._final_checkpoint_model(checkpoint=checkpoint,controller_seed=a.controller,device=device)
    checkpoint_hash=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    identity=[a.prior,a.controller,a.stream,a.device,a.smoke]
    root=a.output/a.prior/f'controller_{a.controller}'/f'stream_{a.stream}'
    graphs={x:base._initial_corrupt_graph() for x in ['N','ES']};history={}
    acquisition=worlds(a.prior,a.stream,'acquire',a.smoke)
    frozen=None
    if a.phase=='evaluate':
        all_rows=[]
        previous={x:g.to_json() for x,g in graphs.items()}
        for world in acquisition:
            success=root/'acquire'/f'world_{world}.json'
            excluded=root/'eligibility'/'acquire'/f'world_{world}.json'
            if not success.exists() and excluded.exists():
                exclusion=json.loads(excluded.read_text())
                assert exclusion['identity']==identity and exclusion['world']==world
                assert exclusion['graphs_before']==exclusion['graphs_after']==previous
                continue
            row=json.loads(success.read_text())
            assert row['identity']==identity and row['checkpoint_sha256']==checkpoint_hash
            assert row['world']==world and row['graphs_before']==previous
            previous=row['graphs_after']
            all_rows.append(row)
        graphs={x:base.v11.GraphState.from_json(previous[x]) for x in ['N','ES']}
        frozen={x:g.to_json() for x,g in graphs.items()}
        signatures={x:base._decision_signature(base.v11.TargetProvider(g,mutable=False)) for x,g in graphs.items()}
        base._atomic_json({'schema':SCHEMA,'identity':identity,'all_acquisition_worlds':acquisition,
            'all_acquisition_complete':len(all_rows)==len(acquisition),'all_acquisition_attempted':True,
            'acquisition_eligible':len(all_rows),'acquisition_planned':len(acquisition),
            'eligibility_amendment':'pre-handoff PlannerError terminal_or_horizon or no_reachable_goal; conditional sensitivity',
            'full_graphs':frozen,'full_graph_sha256':digest(frozen),
            'all_31_decision_signatures':signatures,'repair':{x:repair(base,g,a.prior) for x,g in graphs.items()},
            'checkpoint_sha256':checkpoint_hash,'optimizer_steps':0},root/'freeze_certificate_eligibility.json')
    for world in worlds(a.prior,a.stream,a.phase,a.smoke):
        path=root/a.phase/f'world_{world}.json'
        excluded=root/'eligibility'/a.phase/f'world_{world}.json'
        unreplayable=root/'unreplayable_start'/a.phase/f'world_{world}.json'
        if path.exists():
            row=json.loads(path.read_text());assert row['identity']==identity and row['checkpoint_sha256']==checkpoint_hash
            if a.phase=='acquire':
                assert row['graphs_before']=={x:g.to_json() for x,g in graphs.items()}
                graphs={x:base.v11.GraphState.from_json(row['graphs_after'][x]) for x in ['N','ES']};history=row['es_history_after']
            else:assert row['graphs_after']==frozen
            continue
        if unreplayable.exists():
            exclusion=json.loads(unreplayable.read_text())
            assert exclusion['identity']==identity and exclusion['world']==world
            assert exclusion['graphs_before']==exclusion['graphs_after']=={x:g.to_json() for x,g in graphs.items()}
            continue
        if excluded.exists():
            exclusion=json.loads(excluded.read_text())
            assert exclusion['identity']==identity and exclusion['world']==world
            assert exclusion['graphs_before']==exclusion['graphs_after']=={x:g.to_json() for x,g in graphs.items()}
            assert exclusion['es_history_before']==exclusion['es_history_after']==history
            continue
        kind=11 if a.phase=='acquire' else 21
        tu,au=base._uniforms(a.controller,world,a.stream,kind),base._uniforms(a.controller,world,a.stream,kind+1)
        started=time.monotonic();before={x:g.to_json() for x,g in graphs.items()}
        try:
            prefix,handoffs=open_arm_handoffs(world,('N','ES'))
        except (PlannerError,HandoffError) as error:
            is_unreplayable=isinstance(error,HandoffError) and str(error)=='PC-3 replay did not reach a live stepped handoff'
            if not is_unreplayable and not (isinstance(error,PlannerError) and str(error) in {'terminal_or_horizon','no_reachable_goal'}):raise
            assert before=={x:g.to_json() for x,g in graphs.items()}
            base._atomic_json({'schema':'neucom-es-prefix-eligibility/v1','identity':identity,'phase':a.phase,
                'world':world,'classification':'UNREPLAYABLE_START' if is_unreplayable else 'PRE_HANDOFF_COMMON_START_INELIGIBLE','reason':str(error),
                'exception_type':type(error).__module__+'.'+type(error).__name__,
                'graphs_before':before,'graphs_after':before,'es_history_before':copy.deepcopy(history),
                'es_history_after':copy.deepcopy(history),'arm_steps':{'N':0,'ES':0},
                'is_observation':False,'no_replacement_world':True,'eligibility_sensitivity':True,
                'wall_seconds':time.monotonic()-started},unreplayable if is_unreplayable else excluded)
            print(json.dumps({'phase':a.phase,'world':world,'status':'PRE_HANDOFF_INELIGIBLE','arm_steps':0}),flush=True)
            continue
        arms={}
        try:
            for arm in ['N','ES']:
                arm_started=time.monotonic()
                arms[arm]=base._run_arm(model=model,handoff=handoffs[arm],provider=base.v11.TargetProvider(graphs[arm],mutable=a.phase=='acquire'),
                    device=device,target_uniforms=tu,action_uniforms=au,mode=arm,world=world,
                    es_history=history if a.phase=='acquire' and arm=='ES' else None,
                    selection_mode='ordinary' if a.phase=='evaluate' else None)
                arms[arm]['wall_seconds']=time.monotonic()-arm_started
        finally:
            for h in handoffs.values():h.close()
        after={x:g.to_json() for x,g in graphs.items()}
        if a.phase=='evaluate':
            assert after==frozen==before
            assert all(not x['es_challenges'] and x['optimizer_steps']==0 for x in arms.values())
            assert all(base._decision_signature(base.v11.TargetProvider(graphs[x],mutable=False))==signatures[x] for x in ['N','ES'])
        base._atomic_json({'schema':SCHEMA,'identity':identity,'phase':a.phase,'world':world,'arms':arms,
            'recovery_runner':'run_es_seeds_eligibility.py','eligibility_amendment_sensitivity':True,
            'checkpoint_sha256':checkpoint_hash,'graphs_before':before,'graphs_after':after,'es_history_after':history,
            'graph_sha256':digest(after),'repair':{x:repair(base,g,a.prior) for x,g in graphs.items()},
            'source':str(base.__file__),'source_sha256':hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest(),
            'target_window':1000,'horizon':10000,'paired_uniforms':[a.controller,world,a.stream,kind],
            'prefix_actions':len(prefix),'wall_seconds':time.monotonic()-started,'frozen_graph_verified':a.phase=='evaluate'},path)
        print(json.dumps({'prior':a.prior,'controller':a.controller,'stream':a.stream,'phase':a.phase,'world':world,
            'R':{x:r['R'] for x,r in arms.items()},'seconds':time.monotonic()-started}),flush=True)
if __name__=='__main__':main()


