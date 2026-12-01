"""Round2 registered native-reset teacher BC; never modifies historical kernels."""
import os, sys, json, time, hashlib, argparse, importlib.util
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=Path('/opt/evidence/neucom_20261118_strong_course_bundle')
PUBLIC=Path('/opt/evidence/npub19_final2/work')
sys.path[:0]=[str(BASE),str(PUBLIC),str(PUBLIC/'revision_neucom_20261118_extension/experiments/native_blind'),'/opt/evidence/neucom_public_build_20261118_2238/work17/revision_neucom_20261117/experiments/real_priors']
import ruamel.yaml as yaml
yaml.safe_load=lambda text:yaml.YAML(typ='safe',pure=True).load(text)
import crafter
from experiments.alpagd_rl.formal_20260810.oracle.frontier import CANONICAL_ACHIEVEMENT_IDS
from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.observable import INVENTORY_NAMES
TARGETS=tuple(CANONICAL_ACHIEVEMENT_IDS)
OTHER=tuple(sorted(set(TARGETS)-{'eat_cow','make_iron_sword'}))
TRAIN_TARGETS=('eat_cow',)*11+('make_iron_sword',)+OTHER
assert len(TARGETS)==22 and len(TRAIN_TARGETS)==32

class StableEnv(crafter.Env):
    """Evaluation-only stable object-id enumeration; installed library unchanged."""
    def _balance_object(self,chunk,objs,cls,*args,**kwargs):
        key=lambda obj:int(self._world._obj_map[tuple(obj.pos)])
        ordered=sorted(objs,key=key)
        assert all(key(o)>0 for o in ordered)
        return super()._balance_object(chunk,ordered,cls,*args,**kwargs)

def save(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)

class PublicCapture:
    """Mirrors pinned adapter fields; absolute position discarded after ego delta."""
    def __init__(self):self.pos=None;self.ach=None;self.prev=-1
    def capture(self,env,obs,target,age):
        p=env._player;pos=np.asarray(p.pos,dtype=np.int64)
        achieved=np.asarray([int(p.achievements[n]>0) for n in TARGETS],np.float32)
        row={'pixels':np.asarray(obs,np.uint8).copy(),
             'hud16':np.asarray([p.inventory[n] for n in INVENTORY_NAMES],np.float32),
             'achieved22':achieved,'prev_action':np.int64(self.prev),
             'prev_observable_achievement_delta':np.zeros(22,np.float32) if self.ach is None else np.maximum(0,achieved-self.ach),
             'ego_delta':np.zeros(2,np.float32) if self.pos is None else (pos-self.pos).astype(np.float32),
             'facing':np.asarray(p.facing,np.float32),
             'episode_boundary':np.bool_(self.pos is None),
             'target_onehot22':np.eye(22,dtype=np.float32)[TARGETS.index(target)],
             'normalized_target_age':np.float32(min(age,1000)/1000)}
        self.pos=pos.copy();self.ach=achieved.copy();return row

def collect_one(spec):
    seed,target,out=spec
    os.sched_setaffinity(0,{4+seed%20})
    from run_native_blind import Full22,NativeReadOnlyView
    env=crafter.Env(seed=seed);obs=env.reset();capture=PublicCapture();rows=[]
    def step(action):
        nonlocal obs
        row=capture.capture(env,obs,target,len(rows));row['labels']=np.int64(action)
        result=env.step(int(action));obs=result[0];capture.prev=int(action);rows.append(row);return result
    start=time.time()
    try:
        teacher=Full22(NativeReadOnlyView(env),step,horizon=192)
        response=teacher.execute(target)
        report={'seed':seed,'target':target,'steps':len(rows),'response':response,'hit':bool(env._player.achievements[target]),'seconds':time.time()-start}
        if rows:np.savez_compressed(Path(out)/f'{seed}.npz',**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
        save(Path(out)/f'{seed}.json',report)
        return report
    finally:
        if hasattr(env,'close'):env.close()

def collect(smoke=False):
    from concurrent.futures import ProcessPoolExecutor
    out=HERE/('smoke_corpus' if smoke else 'corpus');out.mkdir(exist_ok=True)
    seeds=range(41099000,41099004) if smoke else range(41100000,41100512)
    specs=[(s,TRAIN_TARGETS[(s-seeds.start)%32],str(out)) for s in seeds]
    assert not any(out.glob('*.json')),'Refuse corpus replacement'
    save(out/'protocol.lock',{'seeds':list(seeds),'targets':TARGETS,'slots':TRAIN_TARGETS,'limit':192,'replacement':False,'native_reset':True,'smoke':smoke})
    start=time.time()
    with ProcessPoolExecutor(max_workers=min(20,len(specs))) as pool:
        reports=list(pool.map(collect_one,specs))
    save(out/'summary.json',{'rows':reports,'positions':sum(r['steps'] for r in reports),'seconds':time.time()-start})

def make_model():
    # Isolated module object: change option cardinality only for NEW architecture.
    import torch
    path=BASE/'experiments/alpagd_rl/formal_20260810/pc3_v9_observation_consistent/model.py'
    spec=importlib.util.spec_from_file_location('round2_isolated_model22',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.OPTION_COUNT=22
    return module.TargetFreeRecurrentPolicy()

def policy_forward(model,batch,hidden=None):
    values=dict(batch);values.pop('labels',None);values.pop('valid',None)
    values['target_onehot5']=values.pop('target_onehot22')
    return model(**values,hidden=hidden)

def configure():
    import torch
    os.sched_setaffinity(0,{0,1,2,3})
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.78)

def train(seed):
    import torch
    configure();out=HERE/f'controller_{seed}';out.mkdir(exist_ok=True)
    assert not (out/'checkpoint.pt').exists(),'No replacement or tuning'
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);rng=np.random.default_rng(seed)
    files=sorted((HERE/'corpus').glob('*.npz'))
    reports=json.loads((HERE/'corpus/summary.json').read_text())['rows']
    assert len(reports)==512 and len(files)==sum(r['steps']>0 for r in reports)
    episodes=[]
    for file in files:
        with np.load(file) as z:episodes.append({k:torch.from_numpy(z[k].copy()).cuda() for k in z.files})
    model=make_model().cuda();optimizer=torch.optim.Adam(model.parameters(),lr=2.5e-4)
    save(out/'protocol.json',{'seed':seed,'updates':4000,'positions_per_update':256,'sequence':32,'batch':8,'lr':2.5e-4,'fresh_initialization':True,'target_order':TARGETS,'corpus_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},'policy_input_privilege':False})
    start=time.time();positions=0;target_positions=torch.zeros(22,device='cuda',dtype=torch.int64)
    for update in range(1,4001):
        # Every selected sequence has 32 real positions; short episodes sampled cyclically
        # with explicit recurrent boundary on each wrap, no invented padded labels.
        picked=[episodes[int(rng.integers(len(episodes)))] for _ in range(8)]
        batches=[]
        for ep in picked:
            n=len(ep['labels']);begin=int(rng.integers(n));idx=(torch.arange(32,device='cuda')+begin)%n
            one={k:v[idx] for k,v in ep.items()};one['episode_boundary']=one['episode_boundary'].clone();one['episode_boundary'][0]=True
            batches.append(one)
        batch={k:torch.stack([b[k] for b in batches],dim=1) for k in batches[0]}
        target_positions+=batch['target_onehot22'].sum((0,1)).long()
        optimizer.zero_grad(set_to_none=True)
        pred=policy_forward(model,batch)['policy_logits']
        loss=torch.nn.functional.cross_entropy(pred.reshape(-1,17),batch['labels'].reshape(-1))
        if not torch.isfinite(loss):raise RuntimeError('nonfinite loss: no retry')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step();positions+=256
        if update%100==0:
            torch.cuda.synchronize();elapsed=time.time()-start
            receipt={'update':update,'loss':float(loss),'positions':positions,'seconds':elapsed,'positions_per_second':positions/elapsed,'gpu_allocated':torch.cuda.memory_allocated(),'gpu_peak':torch.cuda.max_memory_allocated()}
            with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(receipt)+'\n')
            print(json.dumps(receipt),flush=True)
    torch.save({'model':model.cpu().state_dict(),'seed':seed,'completed_updates':4000,'target_order':TARGETS,'architecture':'fresh22 postGRU heads, original public recurrent encoder'},out/'checkpoint.pt')
    save(out/'complete.json',{'seed':seed,'updates':4000,'positions':positions,'seconds':time.time()-start,'checkpoint_sha256':hashlib.sha256((out/'checkpoint.pt').read_bytes()).hexdigest(),'sampling':'positive-length map-uniform, cyclic32, reset every wrap and chunk start','zero_length_maps':sum(r['steps']==0 for r in reports),'realized_target_positions':dict(zip(TARGETS,target_positions.cpu().tolist()))})

def forced(seed):
    import torch
    configure();path=HERE/f'controller_{seed}/checkpoint.pt'
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    assert checkpoint['completed_updates']==4000 and tuple(checkpoint['target_order'])==TARGETS
    model=make_model().cuda().eval();model.load_state_dict(checkpoint['model'])
    output=path.parent/'forced.json';assert not output.exists()
    reports=[]
    uniforms=np.stack([np.random.default_rng(np.random.SeedSequence([s,0,1,41101999])).random(192) for s in range(41102000,41102032)])
    for target in ('eat_cow','make_iron_sword'):
        envs=[StableEnv(seed=s) for s in range(41102000,41102032)]
        observations=[env.reset() for env in envs];captures=[PublicCapture() for _ in envs]
        hidden=model.initial_hidden(32,device='cuda');done=[False]*32;steps=[0]*32;hits=[False]*32
        traces=[[] for _ in envs]
        for age in range(192):
            rows=[cap.capture(env,obs,target,age) for cap,env,obs in zip(captures,envs,observations)]
            batch={k:torch.from_numpy(np.stack([r[k] for r in rows])[None]).cuda() for k in rows[0]}
            with torch.inference_mode():
                result=policy_forward(model,batch,hidden);hidden=result['final_hidden']
                probability=torch.softmax(result['policy_logits'][0].float(),dim=-1).cpu().numpy()
                actions=np.minimum(16,(np.cumsum(probability,axis=-1)<=uniforms[:,age,None]).sum(-1)).tolist()
            for i,(env,action) in enumerate(zip(envs,actions)):
                if done[i]:continue
                result=env.step(action);observations[i]=result[0];captures[i].prev=action;steps[i]+=1
                traces[i].append({'action':int(action),'target_count':int(result[3]['achievements'][target]),'terminal':bool(result[2])})
                hits[i]=bool(result[3]['achievements'][target]);done[i]=bool(result[2]) or hits[i]
            if all(done):break
        reports.extend({'seed':41102000+i,'target':target,'hit':hits[i],'steps':steps[i],'trace':traces[i],'final_achievements':dict(envs[i]._player.achievements)} for i in range(32))
    save(output,{'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'stable_object_enumeration':True,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'action_selection':'float32 softmax inverseCDF; SeedSequence(world,0,1,41101999); shared fits and targets','rows':reports,'hits':{t:sum(r['hit'] for r in reports if r['target']==t) for t in ('eat_cow','make_iron_sword')}})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['smoke','collect','train','forced']);parser.add_argument('--seed',type=int)
    args=parser.parse_args()
    if args.mode=='smoke':collect(True)
    elif args.mode=='collect':collect()
    elif args.mode=='train':
        assert args.seed in (41101001,41101002);train(args.seed)
    else:
        assert args.seed in (41101001,41101002);forced(args.seed)
