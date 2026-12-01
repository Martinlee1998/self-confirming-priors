"""CPU-only strict state loading for all 14 packaged frozen actors.

No forward pass, CUDA initialization, simulator reset, graph update or rollout.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    assert not a.out.exists()
    root=a.stage.resolve()
    spec=importlib.util.spec_from_file_location('b_asset_portable_entry',root/'numerical_control/run.py')
    entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
    graph,e,_,_,_,_=entry.bindings(root)
    import torch
    from portable_bindings import manifest
    assert not torch.cuda.is_initialized()
    panels={v['actor']:v for v in manifest()['panels'] if v['actor']!='script'}
    result={}
    for actor,panel in sorted(panels.items()):
        stage=panel['stage'];seed=int(actor.split('_')[1])
        path=(root/f'runtime/compute/controller_{seed}/checkpoint.pt' if actor.startswith('legacy_')
              else root/f'experiments/capacity/{actor}/checkpoint_{stage}.pt')
        data=torch.load(path,map_location='cpu',weights_only=False)
        assert data['seed']==seed and data['completed_updates']==stage
        assert tuple(data['target_order'])==e.TARGETS
        model=e.make_model().eval()
        model.load_state_dict(data['model'],strict=True)
        assert all(t.device.type=='cpu' for t in model.state_dict().values())
        result[actor]=dict(member=path.relative_to(root).as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           seed=seed,completed_updates=stage,strict_model_state=True)
        del model,data
    assert len(result)==14 and not torch.cuda.is_initialized()
    receipt=dict(passed=True,checkpoints=result,checkpoint_loads=14,model_forwards=0,
                 cuda_initialized=False,environment_resets=0,policy_executions=0)
    with a.out.open('x',encoding='utf8') as f:json.dump(receipt,f,indent=2);f.write('\n')
    print('All14 frozen actors strictly loaded on CPU; no forwards/reset/CUDA.')


if __name__=='__main__':main()
