import json,hashlib
from collections import Counter
from pathlib import Path
import neural22 as n
rows=json.loads((n.HERE/'corpus/summary.json').read_text())['rows']
summary={t:{'maps':sum(r['target']==t for r in rows),'positions':sum(r['steps'] for r in rows if r['target']==t),'hits':sum(r['hit'] for r in rows if r['target']==t),'zero_length':sum(r['steps']==0 for r in rows if r['target']==t)} for t in n.TARGETS}
assert len(rows)==512 and len({r['seed'] for r in rows})==512
assert all(r['steps']<=192 and r['target']==n.TRAIN_TARGETS[(r['seed']-41100000)%32] for r in rows)
for file in sorted((n.HERE/'corpus').glob('*.npz')):
    with n.np.load(file) as z:
        assert set(z)=={'pixels','hud16','achieved22','prev_action','prev_observable_achievement_delta','ego_delta','facing','episode_boundary','target_onehot22','normalized_target_age','labels'}
        assert z['pixels'].shape[1:]==(64,64,3)
        assert z['episode_boundary'][0] and z['prev_action'][0]==-1
        assert n.np.all(n.np.abs(z['ego_delta']).sum(-1)<=1)
        assert n.np.all(z['target_onehot22'].sum(-1)==1)
        assert z['labels'].min()>=0 and z['labels'].max()<17
n.save(n.HERE/'corpus_audit.json',{'passed':True,'maps':512,'targets':summary,'training_enum_deviation':'native Crafter enumeration, not evaluation stable-sort subclass; unpaired shared teacher data; not replaced','sampling':'positive-length map-uniform; 8 chunks x32; short episodes cycle with exact step0 public data and recurrent reset on every wrap','input_privilege':False})
print(json.dumps(summary,indent=2))
