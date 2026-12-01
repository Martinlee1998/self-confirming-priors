"""Bounded frozen-controller acquisition and correct-graph competence anchor."""
import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import types

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BASE=ROOT/'experiments/alpagd_rl/formal_20260810'
sys.path[:0]=[str(HERE/'deps'),str(ROOT),str(BASE/'pc3_v10_real_integration')]
sys.path.append('${PYTHON_SITE_PACKAGES}')
import ruamel.yaml as yaml
yaml.safe_load=lambda text:yaml.YAML(typ='safe',pure=True).load(text)
# The formal source fingerprint guard requires installed Crafter 1.8.3,
# not the unrelated vendored 1.6.2 SEA environment.
os.environ.update(PC3_V10_SRC=str(BASE/'pc3_v10_real_integration'),PC3_V9_ROOT=str(ROOT),PC3_V11_SRC=str(BASE/'pc3_v11_graph_recovery'))
import numpy as np
import torch
from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.model import TargetFreeRecurrentPolicy
from experiments.alpagd_rl.formal_20260810.pc3_long_horizon.handoff import open_arm_handoffs

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--worlds',type=int,default=2)
    p.add_argument('--horizon',type=int,default=4000)
    p.add_argument('--input',type=Path,default=HERE)
    a=p.parse_args()
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.30)
    path=BASE/'pc3_v13_evidence_seeking/run_evidence_seeking.py'
    spec=importlib.util.spec_from_file_location('curricula_original_v13',path)
    base=importlib.util.module_from_spec(spec);sys.modules[spec.name]=base;spec.loader.exec_module(base)
    base.HORIZON=a.horizon
    device=torch.device('cuda')
    for checkpoint in sorted(a.input.glob('seed_*/checkpoint.pt')):
        out=checkpoint.parent/'evaluation';out.mkdir(exist_ok=True)
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        model=TargetFreeRecurrentPolicy().to(device);model.load_state_dict(state['model']);model.eval()
        graphs={x:base._initial_corrupt_graph() for x in ['N','ES']}; history={}
        for ordinal in range(a.worlds):
            world=2026112000+ordinal
            row_path=out/f'world_{world}.json'
            if row_path.exists():
                old=json.loads(row_path.read_text());history=old['es_history_after']
                graphs={x:base.v11.GraphState.from_json(old['graphs_after'][x]) for x in ['N','ES']}
                continue
            # Identical worlds and uniforms across both curricula and controller seeds.
            rng=np.random.default_rng(np.random.SeedSequence([20261117,world,0]))
            tu=rng.random(a.horizon+1);au=rng.random(a.horizon+1)
            prefix,handoffs=open_arm_handoffs(world,('O','N','ES'))
            rows={}
            try:
                for arm in ('O','N','ES'):
                    graph=base._initial_eval_graph('O') if arm=='O' else graphs[arm]
                    rows[arm]=base._run_arm(model=model,handoff=handoffs[arm],provider=base.v11.TargetProvider(graph,mutable=arm!='O'),
                        device=device,target_uniforms=tu,action_uniforms=au,mode=arm,world=world,
                        es_history=history if arm=='ES' else None,selection_mode='ordinary' if arm=='O' else None)
            finally:
                for h in handoffs.values():h.close()
            result={'scope':'BC-only matched curriculum pilot, not published final PPO controllers',
                'seed':state['seed'],'curriculum':state['order'],'epochs':state['epochs'],'world':world,
                'horizon':a.horizon,'target_window':base.TARGET_WINDOW,'handoff_prefix_actions':len(prefix),
                'arms':rows,'graphs_after':{x:g.to_json() for x,g in graphs.items()},'es_history_after':history,
                'strict_pair_definition':'source and target both first hit, source strictly before target; unchanged v13 code',
                'anchor':'O correct-graph competence; no equivalence assumed from equal training budget'}
            temp=row_path.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(row_path)
            print(state['seed'],state['order'],world,{x:(r['R'],r['first_hit_order']) for x,r in rows.items()},flush=True)
        del model
        torch.cuda.empty_cache()

if __name__=='__main__':main()
