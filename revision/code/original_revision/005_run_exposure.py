"""Actual teacher target-exposure courses and paired budgeted finetuning."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
V10=Path('${ORIGINAL_EXPERIMENTS_ROOT}/pc3_v10_real_20260820/src')
sys.path.insert(0,str(V10))
import teacher_catalog as tc
from four_controller_bc_pilot import _tensorize_teacher_catalog_attempt
from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.model import TargetFreeRecurrentPolicy
from experiments.alpagd_rl.formal_20260810.pc3_long_horizon.handoff import plan_prefix,replay_prefix,open_arm_handoffs
from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.live_adapter import LiveObservableAdapter
from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.explore_teacher import ObservationConsistentTeacher

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
def collect(order):
    path=ROOT/f'teacher_{order}.pkl'
    if path.exists():return pickle.loads(path.read_bytes())
    attempts=[];requested={x:0 for x in 'ABCDE'};hits={x:0 for x in 'ABCDE'};terminals=0
    names=dict(tc.TARGET_ITEMS)
    for world in range(21000001,21000009):
        prefix=plan_prefix(world);ordinal=0;h=replay_prefix(world,prefix,ordinal=ordinal)
        adapter=LiveObservableAdapter();teacher=ObservationConsistentTeacher();prev=-1;rows=[];events=[]
        try:
            for step in range(500):
                target=order[step//100];obs=adapter.capture(h,prev_action=prev)
                decision=teacher.decide(obs,names[target]);before=dict(h.achievements)
                row=tc._public_row(obs,decision,target_code=target,target=names[target],target_age_actions=step%100,
                    episode_boundary=prev==-1,world_seed=world,stream=0,base_prefix_id=f'exposure:{world}:{ordinal}')
                h.step(int(decision.action));requested[target]+=1;prev=int(decision.action)
                new=[x for x in 'ABCDE' if h.achievements.get(names[x],0)>before.get(names[x],0)]
                for x in new:hits[x]+=1
                row['terminal_after']=bool(h.terminal);rows.append(row)
                if new or h.terminal:events.append({'step':step+1,'requested_target':target,'new_hits':new,'terminal':bool(h.terminal)})
                if h.terminal:terminals+=1
                if h.terminal and step<499:
                    h.close();ordinal+=1;h=replay_prefix(world,prefix,ordinal=ordinal)
                    adapter=LiveObservableAdapter();teacher=ObservationConsistentTeacher();prev=-1
        finally:h.close()
        attempts.append({'attempt_kind':'real_target_exposure','trajectory':rows,'world':world,'events':events})
        print('COLLECT',order,world,len(rows),flush=True)
    result={'order':order,'attempts':attempts,'requested_and_executed_steps':requested,'actual_achievement_hits':hits,'terminals':terminals}
    assert sum(requested.values())==4000 and all(x==800 for x in requested.values())
    with path.open('wb') as handle:pickle.dump(result,handle)
    write(ROOT/f'teacher_{order}_audit.json',{k:v for k,v in result.items() if k!='attempts'}|{'world_events':[{'world':a['world'],'events':a['events']} for a in attempts]})
    return result
def load_base():
    path=Path('${ORIGINAL_EXPERIMENTS_ROOT}/pc3_v13_evidence_seeking_20260827/src/run_evidence_seeking.py')
    spec=importlib.util.spec_from_file_location('exposure_original_v13',path);b=importlib.util.module_from_spec(spec);sys.modules[spec.name]=b;spec.loader.exec_module(b);return b
def cache(source,data,device):
    segments=[]
    with torch.no_grad():
        for i,a in enumerate(data['attempts']):
            ep=_tensorize_teacher_catalog_attempt(a,i)['inputs'];hidden=source.initial_hidden(1,device=device)
            for start in range(0,496,16):
                inputs={k:v[start:start+16].to(device) for k,v in ep.items() if k!='labels'}
                segments.append(({k:v.cpu() for k,v in inputs.items()},ep['labels'][start:start+16],hidden.detach().cpu()))
                hidden=source(**inputs,hidden=hidden)['final_hidden']
    return segments
def evaluate(base,model,label,controller,device):
    for world in range(21100001,21100017):
        path=ROOT/'evaluation'/str(controller)/label/f'world_{world}.json'
        if path.exists():continue
        rng=np.random.default_rng(np.random.SeedSequence([controller,world,20261118]));tu=rng.random(10001);au=rng.random(10001)
        _,hs=open_arm_handoffs(world,('O','N','ES'));arms={}
        try:
            for arm in ['O','N','ES']:
                graph=base._initial_eval_graph('O') if arm=='O' else base._initial_corrupt_graph()
                arms[arm]=base._run_arm(model=model,handoff=hs[arm],provider=base.v11.TargetProvider(graph,mutable=arm!='O'),device=device,
                    target_uniforms=tu,action_uniforms=au,mode=arm,world=world,es_history={} if arm=='ES' else None,
                    selection_mode='ordinary' if arm=='O' else None)
        finally:
            for h in hs.values():h.close()
        write(path,{'controller':controller,'label':label,'world':world,'arms':arms,'scope':'independent per-world evidence diagnostic; not persistent 40-world acquisition chain'})
        print('EVAL',controller,label,world,{x:r['R'] for x,r in arms.items()},flush=True)
def main():
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.10)
    assert set(os.sched_getaffinity(0))=={20,21}
    device=torch.device('cuda');base=load_base();data={o:collect(o) for o in ['ABCDE','BACDE']}
    write(ROOT/'exposure_gate.json',{'passed':True,'actual_actions_per_course':4000,'complete_segment_actions_per_course':3968,
        'same_per_target_exposure':800,'source_initializations':[2026081911,2026081912],'held_out_worlds':list(range(21100001,21100017)),
        'training_updates':256,'batch':8,'segment_length':16,'source_recurrent_start_cache':True,'canonical_history_not_erased':True})
    for controller,seed in [(2026081911,2026111801),(2026081912,2026111802)]:
        source=base._final_checkpoint_model(checkpoint=base._checkpoint(controller),controller_seed=controller,device=device)
        source.eval()
        for order in ['ABCDE','BACDE']:
            out=ROOT/'models'/str(controller)/order;out.mkdir(parents=True,exist_ok=True)
            if (out/'complete.json').exists():continue
            segments=cache(source,data[order],device);model=copy.deepcopy(source);model.train()
            opt=torch.optim.Adam(model.parameters(),lr=1e-5);rng=np.random.default_rng(seed);started=time.monotonic();losses=[]
            for update in range(256):
                chosen=[segments[int(i)] for i in rng.integers(len(segments),size=8)]
                inputs={k:torch.cat([s[0][k] for s in chosen],dim=1).to(device) for k in chosen[0][0]}
                labels=torch.cat([s[1] for s in chosen],dim=1).to(device);hidden=torch.cat([s[2] for s in chosen],dim=0).to(device)
                opt.zero_grad(set_to_none=True);result=model(**inputs,hidden=hidden)
                loss=F.cross_entropy(result['policy_logits'].reshape(-1,17),labels.reshape(-1));assert torch.isfinite(loss)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();losses.append(float(loss))
                if update in [0,15,63,127,255]:
                    receipt={'update':update+1,'loss':losses[-1],'seconds':time.monotonic()-started,'peak_gpu_bytes':torch.cuda.max_memory_allocated()}
                    write(out/'progress.json',receipt);print('TRAIN',controller,order,receipt,flush=True)
            torch.save({'model':model.state_dict(),'source_controller':controller,'training_seed':seed,'curriculum':order,'updates':256},out/'checkpoint.pt')
            write(out/'complete.json',{'updates':256,'processed_label_positions':32768,'loss_first':losses[0],'loss_last':losses[-1],'seconds':time.monotonic()-started})
            del model,opt,segments;torch.cuda.empty_cache()
        if os.environ.get('EXPOSURE_TRAIN_ONLY')=='1':
            del source;torch.cuda.empty_cache();continue
        evaluate(base,source,'source',controller,device)
        for order in ['ABCDE','BACDE']:
            model=copy.deepcopy(source);model.load_state_dict(torch.load(ROOT/'models'/str(controller)/order/'checkpoint.pt',map_location=device)['model']);model.eval()
            evaluate(base,model,order,controller,device);del model;torch.cuda.empty_cache()
        del source;torch.cuda.empty_cache()
    write(ROOT/'training_complete.json' if os.environ.get('EXPOSURE_TRAIN_ONLY')=='1' else ROOT/'complete.json',{'status':'TRAINING_COMPLETE_EVAL_PENDING' if os.environ.get('EXPOSURE_TRAIN_ONLY')=='1' else 'COMPLETE','models':6,'held_out_worlds_each':16,'arms_each':3})
if __name__=='__main__':main()
