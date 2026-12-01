import json
import neural22 as n
import numpy as np
import torch
n.configure()
s=json.loads((n.HERE/'corpus/summary.json').read_text())
m=n.make_model().cuda()
with np.load(n.HERE/'smoke_corpus/41099000.npz') as z:
    data={k:torch.from_numpy(z[k][:1,None]).cuda() for k in z.files}
with torch.no_grad():out=n.policy_forward(m,data)
assert tuple(out['policy_logits'].shape)==(1,1,17) and len(m.option_heads)==22
n.save(n.HERE/'contract.json',{'passed':True,'positions':s['positions'],'collection_seconds':s['seconds'],'worlds':len(s['rows']),'heads':22,'parameters':sum(p.numel() for p in m.parameters()),'target_order':n.TARGETS})
print((n.HERE/'contract.json').read_text())
