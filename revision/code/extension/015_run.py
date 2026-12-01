import argparse,concurrent.futures,datetime,hashlib,json,math,os,signal,sys,time,traceback
from pathlib import Path
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[3]
SOURCE=OUT.parents[1]/'deepseek_flash/native'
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
    raw=read(SOURCE/'locked_manifest.json');old=read(SOURCE/'inputs.json');order=nodes();assert raw['nodes']==old['nodes']==order
    assert len(old['slots'])==9 and sum(s['eligible'] for s in old['slots'])==7 and {s['id'] for s in old['slots']}==set(IDS)
    slots=old['slots'];assert read(OUT/'protocol.json')==read(SOURCE/'protocol.json')
    save(OUT/'locked_manifest.json',raw)
    installed=Path(read(OUT.parent/'dry_source_audit.json')['original_balance_file'])
    bindings={str(p.resolve()):sha(p) for p in [SOURCE/'protocol.json',SOURCE/'locked_manifest.json',SOURCE/'inputs.json',SOURCE/'run.py',SOURCE/'audit.py',OUT.parents[1]/'native_blind/run_native_blind.py',OUT.parent/'check.py',installed]}
    inputs={'created_utc':now(),'source_bank':str(SOURCE.resolve()),'copied_protocol_relative_paths_base':str(SOURCE.resolve()),'source_bindings':bindings,'manifest_path':str((OUT/'locked_manifest.json').resolve()),'locked_manifest_sha256':sha(OUT/'locked_manifest.json'),'manifest_semantic_sha256':semantic_sha(raw),'protocol_sha256':sha(OUT/'protocol.json'),'human_protocol_sha256':sha(OUT/'PROTOCOL.md'),'nodes':order,'slots':slots,'code_sha256':sha(Path(__file__)),'backend_sha256':sha(OUT/'stable_backend.py'),'auditor_sha256':sha(OUT/'audit.py'),'coupling_auditor_sha256':sha(OUT/'verify_coupling.py')}
    save(OUT/'inputs.json',inputs);return inputs
def backend():
    from stable_backend import get_backend
    return get_backend()
def deadline_timer():
    end=datetime.datetime.fromisoformat(read(OUT/'GO.json')['absolute_deadline_utc']);assert end.utcoffset() is not None;remaining=end.timestamp()-time.time()
    if remaining<=0:raise TimeoutError('fixed_recheck_deadline')
    def timeout(signum,frame):raise TimeoutError('fixed_recheck_SIGALRM')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    return end.timestamp()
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
    deadline_timer()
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
    a=argparse.ArgumentParser();a.add_argument('command',choices=('prepare','dry-check','formal'));a.add_argument('--manifest',type=Path,default=SOURCE/'locked_manifest.json');args=a.parse_args()
    if args.command=='resources':
        with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:states=[f.result() for f in [pool.submit(resource_state),pool.submit(resource_state)]]
        save(OUT/'resource_receipt.json',{'parent':resource_state(),'workers':states,'max_workers':2,'timestamp_utc':now()});return
    if args.command=='prepare':print(json.dumps({'eligible':[s['id'] for s in prepare(args.manifest)['slots'] if s['eligible']]}));return
    if args.command=='dry-check':
        inputs=read(OUT/'inputs.json');assert len(inputs['slots'])==9 and sum(s['eligible'] for s in inputs['slots'])==7
        assert OUT.resolve()!=SOURCE.resolve() and ROOT.resolve()==OUT.parents[3].resolve()
        save(OUT/'dry_receipt.json',{'environment_constructed':False,'native_actions':0,'registered':9,'eligible':7,'excluded':2,'chains':56,'episodes':2240,'OUT':str(OUT.resolve()),'ROOT':str(ROOT.resolve()),'source_bank':str(SOURCE.resolve()),'source_bindings':inputs['source_bindings'],'reused_worlds':True,'installed_engine_edits':False,'sole_physics_change':'process-local stable spawn enumeration before original _balance_object','code_sha256':sha(Path(__file__)),'backend_sha256':sha(OUT/'stable_backend.py'),'auditor_sha256':sha(OUT/'audit.py'),'coupling_auditor_sha256':sha(OUT/'verify_coupling.py'),'human_protocol_sha256':sha(OUT/'PROTOCOL.md'),'inputs_sha256':sha(OUT/'inputs.json')});print('DRY_PREPARE_PASS_NO_ENVIRONMENT');return
    smoke=args.command=='smoke'
    if smoke:slots=[historical_smoke()];streams=(0,)
    else:
        approval=read(OUT/'GO.json');inputs=read(OUT/'inputs.json')
        assert approval.get('approved_by_parent') is True and approval['inputs_sha256']==sha(OUT/'inputs.json')
        assert inputs['locked_manifest_sha256']==sha(OUT/'locked_manifest.json') and inputs['manifest_semantic_sha256']==semantic_sha(read(Path(inputs['manifest_path'])))
        assert inputs['protocol_sha256']==sha(OUT/'protocol.json') and inputs['code_sha256']==sha(Path(__file__))
        assert inputs['human_protocol_sha256']==sha(OUT/'PROTOCOL.md') and inputs['backend_sha256']==sha(OUT/'stable_backend.py') and inputs['auditor_sha256']==sha(OUT/'audit.py') and inputs['coupling_auditor_sha256']==sha(OUT/'verify_coupling.py')
        assert all(sha(Path(path))==value for path,value in inputs['source_bindings'].items())
        slots=[s for s in inputs['slots'] if s['eligible']];streams=(0,1)
    t0=time.time();end_epoch=deadline_timer()
    if not smoke:save(OUT/'process_receipt.json',{'started_utc':now(),'parent':resource_state(),'max_workers':2,'inputs_sha256':sha(OUT/'inputs.json'),'GO_sha256':sha(OUT/'GO.json'),'eligible_slots':[s['id'] for s in slots],'expected_chains':len(slots)*8,'expected_episodes':len(slots)*8*40})
    pool=concurrent.futures.ProcessPoolExecutor(max_workers=2);errors=[];receipts=[];jobs=[]
    try:
        jobs=[pool.submit(job,s,arm,u,stream,smoke) for s in slots for stream in streams for arm in ('N','blind_probe') for u in ('paired','audit')]
        for f in concurrent.futures.as_completed(jobs):receipts.append(f.result())
    except BaseException as exc:
        errors.append({'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
        for f in jobs:f.cancel()
    finally:pool.shutdown(wait=True,cancel_futures=True)
    if errors:
        failure={'PASS':False,'errors':errors,'completed_chains':len(receipts),'absolute_deadline_utc':read(OUT/'GO.json')['absolute_deadline_utc']};save(OUT/'failure.json',failure);save(OUT/'recheck_receipt.json',failure);return
    save(OUT/('smoke_receipt.json' if smoke else 'formal_receipt.json'),{'scored':not smoke,'completed_utc':now(),'elapsed':time.time()-t0,'workers':2,'affinity':sorted(os.sched_getaffinity(0)),'protocol_sha256':sha(OUT/'protocol.json'),'receipts':receipts,'slots_executed':[s['id'] for s in slots]})
    if not smoke:
        from audit import execute
        execute(False)
        from verify_coupling import execute as verify_coupling
        coupling=verify_coupling()
        save(OUT/'recheck_receipt.json',{'PASS':coupling['PASS'],'complete_chains':len(receipts),'registered_slots':9,'eligible_slots':7,'excluded_slots':2,'episodes':2240,'absolute_deadline_utc':read(OUT/'GO.json')['absolute_deadline_utc'],'installed_engine_modified':False,'physics_condition':'process_local_stable_spawn_order','same_source_bank':str(SOURCE.resolve()),'reused_holdouts_not_new_n':True})
        assert coupling['PASS'],'complete raw bank retained; residual coupling failure forbids acceptance'
        assert time.time()<=end_epoch,'audit exceeded original fixed3h window'
        save(OUT/'pipeline_complete.json',{'PASS':True,'chains':56,'episodes':2240,'registered_slots':9,'eligible_slots':7,'excluded_slots':2,'within_original_fixed_window':True,'absolute_deadline_utc':read(OUT/'GO.json')['absolute_deadline_utc'],'completed_utc':now(),'reused_holdouts_not_new_n':True,'protocol_sha256':sha(OUT/'PROTOCOL.md'),'inputs_sha256':sha(OUT/'inputs.json')})
    assert time.time()<=end_epoch,'audit exceeded fixed3h window'
    signal.setitimer(signal.ITIMER_REAL,0)
if __name__=='__main__':main()
