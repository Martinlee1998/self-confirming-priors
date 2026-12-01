"""Training provenance from teacher records and exact seeded initialization, not test outcomes."""
import collections,hashlib,json
import torch
from teacher import HERE,R2,FOCUS,TARGETS,CYCLE,write_json
from neural22 import make_model

def initial(seed):
    torch.manual_seed(seed);m=make_model();h=hashlib.sha256()
    for name,value in sorted(m.state_dict().items()):
        h.update(name.encode()+b'\0');h.update(str(value.dtype).encode()+b'\0');h.update(str(tuple(value.shape)).encode()+b'\0');h.update(value.detach().contiguous().numpy().tobytes())
    return h.hexdigest()

def main():
    torch.set_num_threads(1);seeds=range(42110001,42110005);hashes={s:initial(s)for s in seeds};assert all(initial(s)==hashes[s]for s in seeds) and len(set(hashes.values()))==4
    full=[json.loads(p.read_text())for p in sorted((HERE/'corpus').glob('[0-9]*.json'))];assert len(full)==5888 and all(r['seed']==42100000+k and r['target']==CYCLE[k%46] for k,r in enumerate(full));old=json.loads((R2/'corpus/summary.json').read_text())['rows'];assert len(old)==512
    results={}
    for name,rows in [('archived512',old),('enriched512',full[:512]),('enriched5888',full)]:
        groups={t:collections.Counter()for t in TARGETS};events=collections.Counter();valid=0;actions=0
        for r in rows:
            g=groups[r['target']];s=r['steps'];z=r.get('target_hit',r.get('hit'));g['attempted']+=1;g['nonempty']+=int(s>0);g['achieved_requested_goal']+=int(z);g['available_teacher_actions']+=s;valid+=s>0;actions+=s
            if 'first_hits'in r:
                events.update(r['first_hits'].keys());g['achieved_requested_goal_at192']+=r['focal_hit_at_192']
        results[name]={'maps':len(rows),'nonempty':valid,'actions':actions,'by_requested_target':groups,'incidental_or_requested_first_hits_by_achievement':events if full[0].keys()==rows[0].keys()else None}
    write_json(HERE/'initialization_and_teacher_exposure.json',{'init_cpu_parameter_and_buffer_sha256':hashes,'independent_repeat_construction_matches':True,'shared_initial_state_across_corpus_controls_for_seeds':[42110001,42110002],'initialization_basis':'reconstruction from the same model constructor and seed; before optimizer updates, not a checkpoint byte hash','corpora':results})
    print('training positions',[(k,v['actions'])for k,v in results.items()],flush=True)
if __name__=='__main__':main()
