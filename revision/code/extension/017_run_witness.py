"""Prospective generic one-sided native hard-block counterexample audit."""
import sys,json,time,hashlib,datetime,concurrent.futures,os
from pathlib import Path
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
sys.path.insert(0,str(OUT.parent/'native_blind'))
from run_native_blind import episode,original_methods,graph

def save(path,value):path.write_text(json.dumps(value,indent=2)+'\n')
def append(path,value):
    with path.open('a') as f:f.write(json.dumps(value)+'\n')
def setup():
    nodes=json.loads((ROOT/'experiments/alpagd_rl/reference/alpagd_reference_graph_crafter_v1.json').read_text())['nodes'];qs=[];types=[]
    for k in (1,2,3):
        raw=json.loads((ROOT/f'results/alpagd_g7_prompt_schema_repair_capture_v1/parsed_outputs/repair_prior_{k}.json').read_text())
        qs.append({(e['from_achievement'],e['to_achievement']):e['prior_probability'] for e in raw['edge_priors']});types.append({(e['from_achievement'],e['to_achievement']) for e in raw['edge_priors'] if e['edge_type']=='soft_facilitator'})
    prior={(a,b):sum(q.get((a,b),.01) for q in qs)/3 for a in nodes for b in nodes if a!=b}
    return nodes,prior,set.intersection(*types)
def job(arm,updater,stream):
    nodes,prior,soft=setup();ns,es=original_methods(nodes);g=graph(ns,prior);label=f'{arm}_{updater}_s{stream}';t0=time.time();train=[];test=[]
    for k in range(20):
        start_active=[(i,j) for i in range(22) for j in range(22) if i!=j and g.probability(i,j)>.5]
        started=datetime.datetime.now(datetime.timezone.utc).isoformat()
        row=episode(ns,es,g,soft,arm,26100001+stream*1000+k,26300001+stream*1000+k,True)
        witnesses=[];hit={n:t['step'] for t in row['trace'] for n in t['first_hits']}
        for i,j in start_active:
            a,b=nodes[i],nodes[j]
            if b in hit and row['counts'][a]==0:
                index=i*22+j;before=g.probability(i,j)
                if updater=='audit':g.beta[index]+=1
                witnesses.append({'source':a,'target':b,'first_target_hit_step':hit[b],'source_count_at_episode_end':0,'source_first_hit':None,'start_active':True,'beta_added':int(updater=='audit'),'posterior_after_paired':before,'posterior_after_audit':g.probability(i,j)})
        row.update({'arm':arm,'updater':updater,'stream':stream,'world_index':k,'started_utc':started,'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'audit_witnesses':witnesses,'graph':g.to_json()})
        append(OUT/f'acquisition_{label}.jsonl',row);train.append({'seed':row['seed'],'hits':sum(bool(v) for v in row['counts'].values()),'steps':len(row['trace']),'witnesses':len(witnesses)})
        print(label,'train',k,train[-1],flush=True)
    frozen=g.to_json();save(OUT/f'frozen_{label}.json',{'arm':arm,'updater':updater,'stream':stream,'graph':frozen})
    for k in range(24):
        row=episode(ns,es,g,soft,'N',26200001+k,26400001+k,False)
        assert row['graph']==frozen
        row.update({'arm':arm,'updater':updater,'stream':stream,'world_index':k});append(OUT/f'evaluation_{label}.jsonl',row);test.append({'seed':row['seed'],'hits':sum(bool(v) for v in row['counts'].values()),'steps':len(row['trace'])})
    result={'arm':arm,'updater':updater,'stream':stream,'train':train,'evaluation':test,'elapsed':time.time()-t0};save(OUT/f'completion_{label}.json',result);print(label,'DONE',flush=True);return result
def main():
    assert not list(OUT.glob('acquisition_*.jsonl')),'refuse accidental append/replay'
    protocol={'frozen_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'streams':4,'train_per_stream':20,'frozen_maps':24,'arms':['N','blind_probe','soft_probe'],'updaters':['paired','audit'],'acquisition_seeds':{s:list(range(26100001+s*1000,26100021+s*1000)) for s in range(4)},'evaluation_seeds':list(range(26200001,26200025)),'choice_seeds':{s:list(range(26300001+s*1000,26300021+s*1000)) for s in range(4)},'evaluation_choice_seeds':list(range(26400001,26400025)),'audit_rule':'Only edges p>.5 at episode START; target actual first hit and prerequisite never hit throughout full native episode; beta+1 once per edge/world AFTER unchanged paired updater. No inverse injection or failure observations. Original cell logs witnesses without applying them.','native_budget':1024,'command_budget':192,'max_decisions':24,'workers':3,'probe_budget':2,'primary_endpoints':['fixed paired-map frozen unique22 achievement counts','actual hard-block witnesses and active-edge shifts','collateral all-edge witnesses and target coverage/failures/native action cost'],'stopping':'fixed endpoint regardless of positive/negative outcome; no bank extension','runtime':'existing local Ubuntu-22.04 neucomrevision.slice, OMP/BLAS1, GPU hidden','script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    save(OUT/'protocol.json',protocol);t0=time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(job,a,u,s) for s in range(4) for a in protocol['arms'] for u in protocol['updaters']]
        results=[f.result() for f in concurrent.futures.as_completed(jobs)]
    save(OUT/'completion.json',{'elapsed':time.time()-t0,'results':results,'acquisition_episodes':480,'evaluation_episodes':576})
if __name__=='__main__':main()
