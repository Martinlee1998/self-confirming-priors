"""Portable pinned-model checkpoint/teacher-tensor smoke, not simulator or training replay."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'pinned_project'))
from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent import model as source
source.OPTION_COUNT=22
def main():
    root=HERE.parent/'compute'; torch.set_num_threads(1)
    path=next(iter(sorted((root/'corpus').glob('*.npz'))))
    with np.load(path) as z:
        batch={k:torch.from_numpy(np.array(z[k][:1],copy=True)).unsqueeze(1) for k in z if k!='labels'}
    batch['target_onehot5']=batch.pop('target_onehot22')
    reports=[]
    for folder in sorted(root.glob('controller_*')):
        state=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=False)
        assert state['completed_updates']==4000 and len(state['target_order'])==22
        model=source.TargetFreeRecurrentPolicy().eval(); model.load_state_dict(state['model'],strict=True)
        with torch.no_grad(): a=model(**batch); b=model(**batch)
        assert a['policy_logits'].shape==(1,1,17) and torch.isfinite(a['policy_logits']).all()
        assert torch.equal(a['policy_logits'],b['policy_logits'])
        reports.append(dict(seed=state['seed'],finite=True,strict_state_dict=True,repeat_bit_identical=True,logits=a['policy_logits'].flatten().tolist()))
    result=dict(passed=True,torch=torch.__version__,numpy=np.__version__,tensor=path.name,checkpoints=reports)
    print(json.dumps(result,indent=2)); return result
if __name__=='__main__': main()
