"""Fixed correct-graph competence; samples actions from frozen policies only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
V=REPO/"experiments/alpagd_rl/formal_20260810"
sys.path.append("${PYTHON_SITE_PACKAGES}")
import crafter
import ruamel.yaml as yaml
yaml.safe_load=lambda text:yaml.YAML(typ="safe",pure=True).load(text)
os.environ.update(PC3_V11_SRC=str(V/"pc3_v11_graph_recovery"),PC3_V10_SRC=str(V/"pc3_v10_real_integration"),PC3_V9_ROOT=str(REPO))
sys.path[:0]=[str(REPO),str(V/"pc3_v13_evidence_seeking")]
import run_evidence_seeking as base
import numpy as np
import torch
from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.model import TargetFreeRecurrentPolicy
from experiments.alpagd_rl.formal_20260810.pc3_long_horizon.handoff import open_arm_handoffs,HandoffError
from experiments.alpagd_rl.formal_20260810.q0_state_bank.planner import PlannerError

SEEDS=(29001101,29001102)
ROLES=("strong","shadow","old_ABCDE")
CASES=[(s,r) for s in SEEDS for r in ROLES]
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(path)

def allowed_exclusion(e):
    return ((isinstance(e,PlannerError) and str(e) in {"terminal_or_horizon","no_reachable_goal"}) or
            (isinstance(e,HandoffError) and str(e) in {"PC-3 prefix continued after terminal","PC-3 replay did not reach a live stepped handoff"}))

def load_all(device,smoke):
    models={};initial={};versions={};final_ids={};sampling={}
    data=None if smoke else json.loads((HERE/"data/collection_complete.json").read_text())
    for s,r in CASES:
        key=f"{s}_{r}"
        m=TargetFreeRecurrentPolicy()
        if smoke:
            # Transport test only. No scored checkpoints or optimizer used.
            initial[key]="fixture"
            final_ids[key]="fixture"
        else:
            folder=(HERE.parent/"from_first_demo"/"models"/f"{s}_ABCDE" if r=="old_ABCDE"
                    else HERE/"models"/key)
            state=torch.load(folder/"checkpoint.pt",map_location="cpu",weights_only=False)
            with (folder/"checkpoint.pt").open("rb") as f:
                final_ids[key]=hashlib.sha256(f.read()).hexdigest()
            receipt=json.loads((folder/"complete.json").read_text())
            budget=2000 if r=="old_ABCDE" else 1000
            assert receipt["updates"]==state["updates"]==budget and state["seed"]==s
            if r!="old_ABCDE":
                assert state["public_inputs_sha256"]==receipt["public_inputs_sha256"]==data["public_inputs_sha256"]
                assert state["sample_plan_sha256"]==receipt["sample_plan_sha256"]
                sampling[key]=state["sample_plan_sha256"]
            assert (state["curriculum"]=="ABCDE" if r=="old_ABCDE" else state["role"]==r)
            m.load_state_dict(state["model"],strict=True)
            initial[key]=state["initial_sha256"]
            del state
        m=m.eval().to(device)
        for p in m.parameters(): p.requires_grad_(False)
        models[key]=m
        versions[key]=tuple(p._version for p in m.parameters())
    if not smoke:
        for s in SEEDS:
            assert initial[f"{s}_strong"]==initial[f"{s}_shadow"]
            assert sampling[f"{s}_strong"]==sampling[f"{s}_shadow"]
        assert initial[f"{SEEDS[0]}_strong"]!=initial[f"{SEEDS[1]}_strong"]
    return models,initial,versions,final_ids

def main(smoke,device_name):
    if not smoke and device_name!="cuda":raise ValueError("Scored panel uses the fixed CUDA device")
    if not smoke and not ((HERE/"training_complete.json").is_file() and (HERE.parent/"from_first_demo/training_complete.json").is_file()):
        raise RuntimeError("All four new checkpoints and completed reference panel required")
    if not smoke and not (HERE/"O_smoke/result.json").is_file():raise RuntimeError("Unscored O transport proof required")
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device=torch.device(device_name)
    if device.type=="cuda":torch.cuda.set_per_process_memory_fraction(.42)
    torch.manual_seed(31299091)
    if smoke:base.HORIZON=16
    horizon=base.HORIZON
    folder=HERE/("O_smoke" if smoke else "O_evaluation")
    models,identities,versions,final_ids=load_all(device,smoke)
    worlds=[31490000] if smoke else list(range(31400000,31400032))
    rows=[];start=time.monotonic()
    for world in worlds:
        path=folder/f"world_{world}.json"
        if path.is_file():
            row=json.loads(path.read_text())
            assert row["world"]==world and row["smoke"]==smoke and row["initializations"]==identities
            if not smoke:assert row["final_checkpoints"]==final_ids
            rows.append(row);continue
        row=dict(world=world,smoke=smoke,scheduled=True,device=device_name,initializations=identities,final_checkpoints=final_ids,
                 common_exclusion=None,checkpoint_arms={},horizon=horizon)
        try:prefix,arms=open_arm_handoffs(world,tuple(models))
        except (PlannerError,HandoffError) as e:
            if not allowed_exclusion(e) or smoke:raise
            row["common_exclusion"]={"type":type(e).__name__,"reason":str(e),"before_policy":True}
        else:
            try:
                row["prefix_actions"]=list(prefix)
                rng=np.random.default_rng(np.random.SeedSequence([20261118,world,314]))
                tu=rng.random(horizon+1);au=rng.random(horizon+1)
                for name,model in models.items():
                    g=base._initial_eval_graph("O");before=g.to_json()
                    h=arms[name]
                    assert h.inventory["wood"]==4 and not any(base._achievement_state(h.achievements).values())
                    r=base._run_arm(model=model,handoff=h,provider=base.v11.TargetProvider(g,mutable=False),
                      device=device,target_uniforms=tu,action_uniforms=au,mode="O",world=world,es_history=None,selection_mode="ordinary")
                    assert before==g.to_json() and not r["es_challenges"] and r["optimizer_steps"]==0
                    assert versions[name]==tuple(p._version for p in model.parameters())
                    row["checkpoint_arms"][name]=r
            finally:
                for h in arms.values():h.close()
        save(path,row);rows.append(row)
        print(world,"excluded" if row["common_exclusion"] else "all six frozen arms",flush=True)
    assert len(rows)==len(worlds)
    save(folder/"result.json",dict(scored=not smoke,scheduled_worlds=len(worlds),
         scored_worlds=sum(r["common_exclusion"] is None for r in rows),
         roles=ROLES,seeds=SEEDS,initializations=identities,final_checkpoints=final_ids,horizon=horizon,
         provider="historical O, frozen ordinary",device=str(device),elapsed_seconds=time.monotonic()-start))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--smoke",action="store_true")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda");args=p.parse_args()
    main(args.smoke,args.device)
