import argparse,concurrent.futures,datetime,hashlib,json,math,os,sys,time
from pathlib import Path
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[3]
IDS=[f'{g}_{k}' for g in ('historical_pro','fresh_pro','flash') for k in (1,2,3)]
def save(p,x):
    assert OUT.resolve() in p.resolve().parents
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n',encoding='utf-8')
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def semantic_sha(raw):return hashlib.sha256(json.dumps({'nodes':raw['nodes'],'slots':raw['slots']},sort_keys=True,separators=(',',':')).encode()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def nodes():return read(ROOT/'experiments/alpagd_rl/reference/alpagd_reference_graph_crafter_v1.json')['nodes']
def projection(slot,order):
    q={}
    for e in slot['edges']:
        a,b=e['source'],e['target'];p=e['prior_probability']
        if a not in order or b not in order or a==b or (a,b) in q:raise ValueError('invalid/duplicate directed pair')
        if isinstance(p,bool) or not isinstance(p,(int,float)) or not math.isfinite(p) or not 0<=p<=1:raise ValueError('invalid probability')
        q[a,b]=p
    return {f'{a}->{b}':q.get((a,b),.01) for a in order for b in order if a!=b}
def prepare(manifest):
    if (OUT/'formal').exists():raise RuntimeError('formal namespace already exists; inputs frozen')
    raw=read(manifest);order=nodes();assert raw['nodes']==order
    assert len(raw['slots'])==9 and {s['id'] for s in raw['slots']}==set(IDS)
    slots=[]
    for name in IDS:
        s=next(s for s in raw['slots'] if s['id']==name);entry={'id':name,'group':name.rsplit('_',1)[0],'manifest_slot':s,'eligible':bool(s['eligible'])}
        if s['eligible']:
            try:entry['q']=projection(s,order)
            except (ValueError,KeyError,TypeError) as exc:entry.update(eligible=False,projection_error=str(exc))
        if entry['eligible']:
            pair='make_iron_sword->eat_cow';entry['diagnostic_input_sword_cow']={'present':any(e['source']=='make_iron_sword' and e['target']=='eat_cow' for e in s['edges']),'p':entry['q'][pair],'active':entry['q'][pair]>.5}
        slots.append(entry)
    save(OUT/'locked_manifest.json',raw)
    inputs={'created_utc':now(),'manifest_path':str(manifest.resolve()),'manifest_sha256':sha(manifest),'locked_manifest_sha256':sha(OUT/'locked_manifest.json'),'manifest_semantic_sha256':semantic_sha(raw),'protocol_sha256':sha(OUT/'protocol.json'),'nodes':order,'slots':slots,'code_sha256':sha(Path(__file__))}
    save(OUT/'inputs.json',inputs);return inputs
def backend():
    sys.path.insert(0,str(OUT.parents[1]/'native_blind'))
    from run_native_blind import episode,original_methods,graph
    return episode,original_methods,graph
def one(row_g,soft,arm,updater,world,rngseed,mutable):
    episode,ns,es,g,order=row_g
    active=[(i,j) for i in range(22) for j in range(22) if i!=j and g.probability(i,j)>.5]
    start=now();r=episode(ns,es,g,soft,arm,world,rngseed,mutable);w=[]
    if mutable:
        hits={n:t['step'] for t in r['trace'] for n in t['first_hits']}
        for i,j in active:
            a,b=order[i],order[j]
            if b in hits and r['counts'][a]==0:
                before=g.probability(i,j)
                if updater=='audit':g.beta[i*22+j]+=1
                w.append({'source':a,'target':b,'target_hit_step':hits[b],'source_end_count':0,'beta_added':int(updater=='audit'),'after_paired':before,'after_audit':g.probability(i,j)})
    r.update(graph=g.to_json(),witnesses=w,started_utc=start,completed_utc=now());return r
def append(p,x):
    assert OUT.resolve() in p.resolve().parents
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a',encoding='utf-8') as f:f.write(json.dumps(x)+'\n')
def job(slot,arm,updater,stream,smoke=False):
    episode,original_methods,graph=backend();order=nodes();ns,es=original_methods(order);q={tuple(k.split('->')):v for k,v in slot['q'].items()};g=graph(ns,q);p=read(OUT/'protocol.json');folder=OUT/('smoke' if smoke else 'formal')/slot['id']/f'{arm}_{updater}'/f'stream_{stream}'
    if (folder/'acquisition.jsonl').exists() or (folder/'evaluation.jsonl').exists():raise RuntimeError('refuse append/replacement')
    save(folder/'started.json',{'slot':slot['id'],'selector':arm,'updater':updater,'stream':stream,'scored':not smoke,'started_utc':now(),'resource':resource_state()})
    run=(episode,ns,es,g,order);train=[];test=[]
    for k in range(1 if smoke else 16):
        r=one(run,set(),arm,updater,p['smoke_world'] if smoke else p['train_world_base']+1000*stream+k,p['smoke_choice_seed'] if smoke else p['choice_rng_base']+1000*stream+k,True)
        r.update(slot=slot['id'],selector=arm,updater=updater,stream=stream,world_index=k,scored=not smoke);append(folder/'acquisition.jsonl',r);train.append({'seed':r['seed'],'hits':sum(v>0 for v in r['counts'].values()),'steps':len(r['trace'])})
        print(slot['id'],arm,updater,stream,'train',k,flush=True)
        if not smoke:append(OUT/'formal_progress.jsonl',{'time_utc':now(),'pid':os.getpid(),'slot':slot['id'],'selector':arm,'updater':updater,'stream':stream,'phase':'acquisition','ordinal':k,'native_steps':len(r['trace'])})
    frozen=g.to_json();save(folder/'frozen.json',frozen)
    for k in range(1 if smoke else 24):
        r=one(run,set(),'N',updater,p['smoke_eval_world'] if smoke else p['eval_world_base']+k,p['smoke_eval_choice_seed'] if smoke else p['eval_rng_base']+k,False);assert r['graph']==frozen and not r['witnesses']
        r.update(slot=slot['id'],selector=arm,updater=updater,stream=stream,world_index=k,scored=not smoke);append(folder/'evaluation.jsonl',r);test.append({'seed':r['seed'],'hits':sum(v>0 for v in r['counts'].values()),'steps':len(r['trace'])})
        if not smoke:append(OUT/'formal_progress.jsonl',{'time_utc':now(),'pid':os.getpid(),'slot':slot['id'],'selector':arm,'updater':updater,'stream':stream,'phase':'frozen','ordinal':k,'native_steps':len(r['trace'])})
    receipt={'slot':slot['id'],'selector':arm,'updater':updater,'stream':stream,'scored':not smoke,'train':train,'test':test,'worker_resource':resource_state()};save(folder/'complete.json',receipt);return receipt
def resource_state():return {'pid':os.getpid(),'affinity':sorted(os.sched_getaffinity(0)),'OMP_NUM_THREADS':os.getenv('OMP_NUM_THREADS'),'OPENBLAS_NUM_THREADS':os.getenv('OPENBLAS_NUM_THREADS'),'MKL_NUM_THREADS':os.getenv('MKL_NUM_THREADS'),'CUDA_VISIBLE_DEVICES':os.getenv('CUDA_VISIBLE_DEVICES'),'cgroup':Path('/proc/self/cgroup').read_text()}
def historical_smoke():
    raw=read(ROOT/'results/alpagd_g7_prompt_schema_repair_capture_v1/parsed_outputs/repair_prior_1.json')
    slot={'id':'historical_pro_1','eligible':True,'edges':[dict(e,source=e['from_achievement'],target=e['to_achievement']) for e in raw['edge_priors']]}
    return dict(slot,q=projection(slot,nodes()),origin='historical raw direct; smoke only; no formal eligibility override')
def main():
    a=argparse.ArgumentParser();a.add_argument('command',choices=('prepare','smoke','formal','resources'));a.add_argument('--manifest',type=Path,default=OUT.parent/'analysis/proposals.json');args=a.parse_args()
    if args.command=='resources':
        with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:states=[f.result() for f in [pool.submit(resource_state),pool.submit(resource_state)]]
        save(OUT/'resource_receipt.json',{'parent':resource_state(),'workers':states,'max_workers':2,'timestamp_utc':now()});return
    if args.command=='prepare':print(json.dumps({'eligible':[s['id'] for s in prepare(args.manifest)['slots'] if s['eligible']]}));return
    smoke=args.command=='smoke'
    if smoke:slots=[historical_smoke()];streams=(0,)
    else:
        approval=read(OUT/'GO.json');inputs=read(OUT/'inputs.json')
        assert approval.get('approved_by_parent') is True and approval['inputs_sha256']==sha(OUT/'inputs.json')
        assert inputs['locked_manifest_sha256']==sha(OUT/'locked_manifest.json') and inputs['manifest_semantic_sha256']==semantic_sha(read(Path(inputs['manifest_path'])))
        assert inputs['protocol_sha256']==sha(OUT/'protocol.json') and inputs['code_sha256']==sha(Path(__file__))
        slots=[s for s in inputs['slots'] if s['eligible']];streams=(0,1)
    t0=time.time()
    if not smoke:save(OUT/'process_receipt.json',{'started_utc':now(),'parent':resource_state(),'max_workers':2,'inputs_sha256':sha(OUT/'inputs.json'),'GO_sha256':sha(OUT/'GO.json'),'eligible_slots':[s['id'] for s in slots],'expected_chains':len(slots)*8,'expected_episodes':len(slots)*8*40})
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(job,s,arm,u,stream,smoke) for s in slots for stream in streams for arm in ('N','blind_probe') for u in ('paired','audit')]
        receipts=[f.result() for f in concurrent.futures.as_completed(jobs)]
    save(OUT/('smoke_receipt.json' if smoke else 'formal_receipt.json'),{'scored':not smoke,'completed_utc':now(),'elapsed':time.time()-t0,'workers':2,'affinity':sorted(os.sched_getaffinity(0)),'protocol_sha256':sha(OUT/'protocol.json'),'receipts':receipts,'slots_executed':[s['id'] for s in slots]})
    if not smoke:
        from audit import execute
        execute(False)
if __name__=='__main__':main()
