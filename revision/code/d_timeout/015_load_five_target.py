"""Load one frozen D behavior policy from the released weights; no training runtime."""
from pathlib import Path
import json
import sys

def load_behavior_policy(actor,weights_dir=None,device='cpu'):
    """Return (frozen PyTorch policy, ordered target names)."""
    import torch
    root=Path(weights_dir).resolve() if weights_dir is not None else Path(__file__).resolve().parent
    manifest=json.loads((root/'model_manifest.json').read_text('utf8'))
    row=next((v for v in manifest['models'] if v['actor']==int(actor)),None)
    if row is None:raise ValueError(f'No released five-target policy for {actor}')
    arch=root/'architecture';sys.path.insert(0,str(arch))
    from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.model import TargetFreeRecurrentPolicy
    if arch not in Path(sys.modules[TargetFreeRecurrentPolicy.__module__].__file__).resolve().parents:
        raise RuntimeError('Use a fresh interpreter: a different five-target architecture is already imported.')
    ck=torch.load(root/row['file'],map_location='cpu',weights_only=True)
    assert ck['actor']==int(actor) and ck['target_order']==manifest['target_order']
    model=TargetFreeRecurrentPolicy();model.load_state_dict(ck['state_dict'],strict=True)
    model.requires_grad_(False);model=model.to(device).eval()
    return model,tuple(ck['target_order'])
