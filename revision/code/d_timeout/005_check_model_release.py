"""Read-only CPU check of all six D behavior-policy exports, with no rollout or fitting."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

TARGETS=('place_table','make_wood_pickaxe','collect_stone','make_stone_pickaxe','collect_iron')
ACTORS=(2026081911,2026081912,2026081913,2026081914,29001101,29001102)

def sha(path):
    hsh=hashlib.sha256()
    with path.open('rb') as h:
        for block in iter(lambda:h.read(1<<20),b''):hsh.update(block)
    return hsh.hexdigest()

def state_sha(state):
    h=hashlib.sha256()
    for key,value in sorted(state.items()):
        t=value.detach().cpu().contiguous()
        h.update(json.dumps([key,str(t.dtype),list(t.shape)],separators=(',',':')).encode()+b'\0')
        h.update(t.numpy().tobytes())
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--out',type=Path);args=ap.parse_args()
    root=args.root.resolve();manifest=json.loads((root/'model_manifest.json').read_text('utf8'))
    assert tuple(manifest['target_order'])==TARGETS and tuple(x['actor'] for x in manifest['models'])==ACTORS
    for path,digest in manifest['architecture'].items():assert sha(root/'architecture'/path)==digest
    for path in manifest['empty_package_markers']:assert (root/'architecture'/path).read_bytes()==b''
    assert sha(root/'load_five_target.py')==manifest['loader_sha256']
    spec=importlib.util.spec_from_file_location('released_five_target_loader',root/'load_five_target.py')
    loader=importlib.util.module_from_spec(spec);spec.loader.exec_module(loader)
    sys.path.insert(0,str(root/'architecture'))
    import torch
    from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.contract import TARGETS as actual_targets
    from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.model import TargetFreeRecurrentPolicy
    assert (root/'architecture') in Path(sys.modules[TargetFreeRecurrentPolicy.__module__].__file__).resolve().parents
    assert tuple(actual_targets)==TARGETS;torch.set_num_threads(1)
    items=[]
    for r in manifest['models']:
        path=root/r['file'];assert sha(path)==r['file_sha256']
        a=torch.load(path,map_location='cpu',weights_only=True)
        assert set(a)=={'format','actor','role','target_order','source_checkpoint_sha256','state_dict'}
        assert a['format']=='MEND-five-target-behavior-weights-v1' and a['actor']==r['actor'] and a['role']==r['role']
        assert tuple(a['target_order'])==TARGETS and a['source_checkpoint_sha256']==r['source_checkpoint_sha256']
        state=a['state_dict'];assert state_sha(state)==r['state_dict_sha256'] and len(state)==r['tensor_count']
        assert r['all_behavior_tensors_byte_identical_to_source'] and set(r['tensor_inventory'])==set(state)
        for key,t in state.items():
            rec=r['tensor_inventory'][key]
            assert list(t.shape)==rec['shape'] and str(t.dtype)==rec['dtype']
            assert bool(torch.isfinite(t).all())
            assert hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()==rec['source_and_export_sha256']
        model,labels=loader.load_behavior_policy(r['actor'],root);assert labels==TARGETS and isinstance(model,TargetFreeRecurrentPolicy)
        assert not model.training and not any(t.requires_grad for t in model.parameters())
        assert len(model.option_heads)==5 and model.option_heads[0].out_features==17
        assert all(torch.equal(t,state[k]) for k,t in model.state_dict().items())
        items.append(dict(actor=r['actor'],tensors=len(state),strict_load=True))
    out=dict(verified=True,actors=items,targets=TARGETS,operations='CPU checkpoint load only; no policy forward, simulator, or optimizer')
    if args.out:
        with args.out.open('x',encoding='utf8') as h:json.dump(out,h,indent=2)
    print(json.dumps(out))

if __name__=='__main__':main()
