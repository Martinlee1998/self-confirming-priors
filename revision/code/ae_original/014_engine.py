"""Native22 engine binding for the isolated incremental experiment."""
import hashlib
import json
import os
from pathlib import Path
import sys

ARCHIVE = Path(__file__).resolve().parents[1] / 'dependencies'
R2 = Path(os.environ.get('NATIVE22_R2', ARCHIVE/'round2'/'compute'))
COHORT = Path(os.environ.get('NATIVE22_COHORT', Path(__file__).resolve().parent))
sys.path.insert(0,str(R2))
import eval_selector22 as e
import torch

FITS = (41101001,41101002)
SLOTS = ('1','2','3','pro_1','pro_2','pro_3')


def proposal(slot):
    """Keep all named slots; projection only replaces explicitly soft scores."""
    assert slot in SLOTS
    p=COHORT/'parsed'/f'{slot}.json'
    data=json.loads(p.read_text(encoding='utf8'))
    raw,soft = {},set()
    for item in data['edge_priors']:
        a,b = item['from_achievement'],item['to_achievement']
        v = item['prior_probability']
        assert a!=b and a in e.IDX and b in e.IDX and (a,b) not in raw and 0<=v<=1
        raw[a,b]=v
        if item['edge_type']=='soft_facilitator':
            soft.add((a,b))
    all_edges={(a,b):raw.get((a,b),.01) for a in e.TARGETS for b in e.TARGETS if a!=b}
    projected={k:(.01 if k in soft else v) for k,v in all_edges.items()}
    return all_edges,projected,soft


def model(fit):
    p=R2/f'controller_{fit}'/'checkpoint.pt'
    protocol=json.loads((R2/'selector22_formal'/'protocol.json').read_text())
    with p.open('rb') as f:
        sha=hashlib.sha256(f.read()).hexdigest()
    assert sha==protocol['fit_checkpoint_hashes'][str(fit)]
    d=torch.load(p,map_location='cpu',weights_only=False)
    assert d['seed']==fit and d['completed_updates']==4000 and tuple(d['target_order'])==e.TARGETS
    m=e.make_model().eval()
    m.load_state_dict(d['model'],strict=True)
    for a in m.parameters():a.requires_grad_(False)
    return m.cuda(),sha


def receipt(path,data):
    p=Path(path)
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8') as h:
        json.dump(data,h,allow_nan=False,indent=2)
