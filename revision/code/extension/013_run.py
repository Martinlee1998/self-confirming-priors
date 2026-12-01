"""Plan-only by default. Full original jobs with isolated paths and tracked Env."""
import argparse, ast, concurrent.futures, datetime, hashlib, importlib.util
import itertools, json, os, signal, sys, time, traceback, types
from pathlib import Path
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[3]
EXP=OUT.parents[1]

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(p,value):
    assert OUT.resolve() in p.resolve().parents
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(f'.{os.getpid()}.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');os.replace(temp,p)
def chain_plan():
    jobs=[]
    for panel,arms,rules in [('mean',('N','blind_probe','soft_probe'),('paired','audit')),('second_family',('N','blind_probe'),('paired','witness'))]:
        for stream,arm,rule in itertools.product(range(4),arms,rules):
            jobs.append({'ordinal':len(jobs),'panel':panel,'arm':arm,'rule':rule,'stream':stream,
                         'source':str(EXP/('native_witness/run_witness.py' if panel=='mean' else 'second_family/evaluate.py')),
                         'output_root':str(OUT/panel),'episodes':44,
                         'acquisition_worlds':list(range((26100001 if panel=='mean' else 28000001)+1000*stream,(26100021 if panel=='mean' else 28000021)+1000*stream)),
                         'frozen_worlds':list(range(26200001,26200025)) if panel=='mean' else list(range(28100001,28100025)),
                         'acquisition_choice_seeds':list(range((26300001 if panel=='mean' else 28200001)+1000*stream,(26300021 if panel=='mean' else 28200021)+1000*stream)),
                         'frozen_choice_seeds':list(range(26400001,26400025)) if panel=='mean' else list(range(28300001,28300025))})
    assert len(jobs)==40 and sum(j['episodes'] for j in jobs)==1760
    return jobs

class RedirectRoot(ast.NodeTransformer):
    count=0
    def visit_Subscript(self,node):
        if ast.dump(node,include_attributes=False)==ast.dump(ast.parse('OUT.parents[2]',mode='eval').body,include_attributes=False):
            self.count+=1;return ast.copy_location(ast.Name(id='SOURCE_ROOT',ctx=ast.Load()),node)
        return self.generic_visit(node)

def transformed_source(path,panel):
    original=ast.parse(path.read_text());tree=ast.parse(path.read_text());count=0
    if panel=='second_family':
        redirect=RedirectRoot();tree=redirect.visit(tree);ast.fix_missing_locations(tree);count=redirect.count
        assert count==1
        class Restore(ast.NodeTransformer):
            def visit_Name(self,node):
                return ast.copy_location(ast.parse('OUT.parents[2]',mode='eval').body,node) if node.id=='SOURCE_ROOT' else node
        restored=Restore().visit(ast.parse(ast.unparse(tree)))
        assert ast.dump(restored,include_attributes=False)==ast.dump(original,include_attributes=False)
    else:assert ast.dump(tree)==ast.dump(original)
    return tree,{'source':str(path),'source_sha256':sha(path),'allowed_ast_change':'OUT.parents[2] -> injected SOURCE_ROOT (input path only)' if count else 'none; original module AST unchanged','changed_expressions':count}

def prepare():
    assert not (OUT/'started.json').exists(),'already started; do not re-prepare'
    jobs=chain_plan();sources=[EXP/'native_witness/run_witness.py',EXP/'native_witness/protocol.json',EXP/'second_family/evaluate.py',EXP/'second_family/PROTOCOL.md',EXP/'second_family/prior.json',EXP/'native_blind/run_native_blind.py',OUT.parent/'check.py']
    sources += [ROOT/f'results/alpagd_g7_prompt_schema_repair_capture_v1/parsed_outputs/repair_prior_{k}.json' for k in (1,2,3)]
    sources += [ROOT/'experiments/alpagd_rl/reference/alpagd_reference_graph_crafter_v1.json',ROOT/'repository_release_20261008/self-confirming-priors/data/llm/context/achievements.json']
    sources += [ROOT/'revision_neucom_20261117/experiments/real_priors'/name for name in ('downstream_sensitivity.py','planner_feasibility.py','audit_real_priors.py')]
    sources += [ROOT/'experiments/alpagd_rl/formal_20260810'/name for name in ('pc3_v11_graph_recovery/run_graph_recovery.py','pc3_v13_evidence_seeking/run_evidence_seeking.py','q0_state_bank/planner.py')]
    installed=Path(read(OUT.parent/'dry_source_audit.json')['original_balance_file'])
    if installed.exists():
        sources.append(installed)
        sources.extend(installed.parent/name for name in ('engine.py','objects.py','worldgen.py'))
    order=read(ROOT/'experiments/alpagd_rl/reference/alpagd_reference_graph_crafter_v1.json')['nodes']
    qorder=read(ROOT/'repository_release_20261008/self-confirming-priors/data/llm/context/achievements.json')['achievement_ids'];assert order==qorder and len(order)==22
    qs=[];soft=[]
    for k in (1,2,3):
        edges=read(ROOT/f'results/alpagd_g7_prompt_schema_repair_capture_v1/parsed_outputs/repair_prior_{k}.json')['edge_priors']
        qs.append({(e['from_achievement'],e['to_achievement']):e['prior_probability'] for e in edges})
        soft.append({(e['from_achievement'],e['to_achievement']) for e in edges if e['edge_type']=='soft_facilitator'})
    mean={f'{a}->{b}':sum(q.get((a,b),.01) for q in qs)/3 for a in order for b in order if a!=b}
    raw=read(EXP/'second_family/prior.json');qwen={f"{e['source']}->{e['target']}":e['q'] for e in raw};assert len(qwen)==len(raw)==462
    save(OUT/'second_family/prior.json',raw)
    save(OUT/'mean/original_protocol.json',read(EXP/'native_witness/protocol.json'))
    ast_proof=[transformed_source(EXP/'native_witness/run_witness.py','mean')[1],transformed_source(EXP/'second_family/evaluate.py','second_family')[1]]
    own=[OUT/name for name in ('run.py','stable_backend.py','audit.py','self_test.py','PROTOCOL.md')]
    inputs={'scope':'full fixed legacy engineering recheck; reused holdouts; no extra shadow','nodes':order,'priors':{'mean':mean,'second_family':qwen},'mean_unanimous_soft':[list(pair) for pair in sorted(set.intersection(*soft))],
            'source_bindings':{str(p.resolve()):sha(p) for p in sources},'code_bindings':{p.name:sha(p) for p in own},'ast_proof':ast_proof,'jobs':jobs,'workers':2,'affinity':[20,22],'memory_max_bytes':6*1024**3,'gpu':False,'native_budget':1024,'command_budget':192,'decision_budget':24,'probe_budget':2,'max_window_seconds':10800,'chains':40,'episodes':1760,'start_time':None}
    save(OUT/'inputs.json',inputs);save(OUT/'plan.json',{'plan_only':True,'environment_execution':False,**inputs})
    print(json.dumps({'plan_only':True,'chains':40,'episodes':1760,'inputs_sha256':sha(OUT/'inputs.json'),'ast_proof':ast_proof}));return inputs

def deadline_timer():
    go=read(OUT/'GO.json');deadline=datetime.datetime.fromisoformat(go['absolute_deadline_utc']);start=datetime.datetime.fromisoformat(go['first_start_utc'])
    assert deadline.utcoffset() is not None and start.utcoffset() is not None
    assert 0 < (deadline-start).total_seconds() <= 10800
    remaining=deadline.timestamp()-time.time()
    if remaining<=0:raise TimeoutError('original_absolute_3h_deadline')
    def timeout(sig,frame):raise TimeoutError('absolute_3h_SIGALRM')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,remaining)
    return deadline.timestamp()

def load_job(panel):
    path=EXP/('native_witness/run_witness.py' if panel=='mean' else 'second_family/evaluate.py')
    tree,_=transformed_source(path,panel);module=types.ModuleType('legacy_'+panel);module.__file__=str(path);module.__dict__['SOURCE_ROOT']=ROOT
    exec(compile(tree,str(path),'exec'),module.__dict__)
    from stable_backend import get_backend
    tracked,_,_=get_backend();module.episode=tracked;module.OUT=OUT/panel
    if panel=='mean':module.ROOT=ROOT
    module.OUT.mkdir(parents=True,exist_ok=True)
    assert OUT.resolve() in module.OUT.resolve().parents
    return module

def execute_job(job):
    deadline_timer();module=load_job(job['panel']);start=now()
    if job['panel']=='mean':result=module.job(job['arm'],job['rule'],job['stream'])
    else:result=module.run((job['arm'],job['rule'],job['stream']))
    save(OUT/'receipts'/f"{job['ordinal']:02d}.json",{'job':job,'started_utc':start,'completed_utc':now(),'result':result})
    return job['ordinal']

def execute():
    inputs=read(OUT/'inputs.json');go=read(OUT/'GO.json');assert go['inputs_sha256']==sha(OUT/'inputs.json')
    assert go.get('root_approved') is True
    assert go['protocol_sha256']==inputs['code_bindings']['PROTOCOL.md']
    for name,value in inputs['code_bindings'].items():assert sha(OUT/name)==value
    for path,value in inputs['source_bindings'].items():assert sha(Path(path))==value
    assert not (OUT/'started.json').exists(),'no automatic restart or append'
    assert set(os.sched_getaffinity(0))=={20,22} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'))
    deadline=deadline_timer();save(OUT/'started.json',{'actual_process_start_utc':now(),'GO':go,'pid':os.getpid(),'affinity':sorted(os.sched_getaffinity(0))})
    pool=None;futures=[]
    try:
        pool=concurrent.futures.ProcessPoolExecutor(max_workers=2)
        futures=[pool.submit(execute_job,job) for job in inputs['jobs']]
        for future in concurrent.futures.as_completed(futures):print(json.dumps({'chain_complete':future.result()}),flush=True)
        pool.shutdown(wait=True);pool=None
        from audit import execute as audit_all
        report=audit_all();assert report['PASS'] and time.time()<deadline
        save(OUT/'pipeline_complete.json',{'PASS':True,'chains':40,'episodes':1760,'completed_utc':now(),'within_original_3h_window':True,'inputs_sha256':sha(OUT/'inputs.json'),'reused_holdouts_not_new_n':True})
    except BaseException as exc:
        for future in futures:future.cancel()
        if pool is not None:
            # Only children owned by this executor, never another service/run.
            owned=list(pool._processes.values())
            for process in owned:
                if process.is_alive():process.terminate()
            for process in owned:process.join(timeout=5)
            for process in owned:
                if process.is_alive():process.kill();process.join(timeout=5)
            pool.shutdown(wait=True,cancel_futures=True)
        save(OUT/'failure.json',{'PASS':False,'type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc(),'completed_receipts':len(list((OUT/'receipts').glob('*.json'))),'partial_effects_not_admissible':True,'time_utc':now()});raise

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--formal',action='store_true');args=ap.parse_args()
    if args.formal:execute()
    elif args.prepare:prepare()
    else:print(json.dumps({'plan_only':True,'jobs':chain_plan(),'chains':40,'episodes':1760,'GO_required':True},indent=2))
