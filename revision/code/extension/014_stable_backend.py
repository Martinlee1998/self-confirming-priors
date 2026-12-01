import datetime,hashlib,json,random,sys,time,types
from pathlib import Path
OUT=Path(__file__).resolve().parent;CACHE=None;HOLDER=[];DEADLINE=None
def sha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def budget():
    if DEADLINE is not None and time.time()>=DEADLINE:raise TimeoutError('fixed_recheck_deadline')
def rng_state(rng):
    s=rng.get_state();return [s[0],s[1].tolist(),int(s[2]),int(s[3]),float(s[4])]
def get_backend():
    global CACHE,DEADLINE
    if CACHE is not None:return CACHE
    budget();sys.path.insert(0,str(OUT.parents[1]/'native_blind'));sys.path.insert(0,str(OUT.parent))
    import run_native_blind as b
    from planner_feasibility import crafter
    from check import State
    go=json.loads((OUT/'GO.json').read_text());end=datetime.datetime.fromisoformat(go['absolute_deadline_utc']);assert end.utcoffset() is not None;DEADLINE=end.timestamp();budget()
    OriginalEnv=crafter.Env;original_episode=b.episode
    class StableTrackedEnv(OriginalEnv):
        def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);HOLDER.append(self)
        def _balance_object(self,chunk,objs,cls,*args,**kwargs):
            key=lambda obj:int(self._world._obj_map[tuple(obj.pos)])
            ordered=sorted(objs,key=key);assert all(key(o)>0 for o in ordered)
            self._recheck_balance_calls+=1;self._recheck_reorders+=int([key(o) for o in objs]!=[key(o) for o in ordered])
            return OriginalEnv._balance_object(self,chunk,ordered,cls,*args,**kwargs)
        def reset(self):
            budget();obs=super().reset()
            dummy=types.SimpleNamespace(actions=[],horizon=1024,done=False);provider=types.SimpleNamespace(graph=types.SimpleNamespace(to_json=lambda:{}))
            full=State(self).capture(dummy,provider,random.Random(0),None,-1,self._player.achievements)
            physical={k:full[k] for k in ('world','env','player')}
            self._recheck_reset_state=physical;self._recheck_reset_sha=sha(physical);self._recheck_world_rng_sha=[];self._recheck_obs_sha=[];self._recheck_raw=[];self._recheck_balance_calls=0;self._recheck_reorders=0
            return obs
        def step(self,action):
            budget();self._recheck_inflight_action=action;r=super().step(action)
            self._recheck_world_rng_sha.append(sha(rng_state(self._world.random)));self._recheck_obs_sha.append(hashlib.sha256(r[0].tobytes()).hexdigest());self._recheck_raw.append({'action':self.action_names[action],'counts':dict(r[3]['achievements']),'inventory':dict(r[3]['inventory']),'done':bool(r[2])})
            self._recheck_inflight_action=None;return r
    crafter.Env=StableTrackedEnv
    def tracked_episode(*args,**kwargs):
        budget();HOLDER.clear()
        try:r=original_episode(*args,**kwargs)
        except BaseException:
            if HOLDER:
                env=HOLDER[-1];p=OUT/'failures'/f'partial_{env._seed}_{time.time_ns()}.json';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps({'seed':env._seed,'reset_sha256':getattr(env,'_recheck_reset_sha',None),'env_step_counter':env._step,'inflight_action':getattr(env,'_recheck_inflight_action',None),'trace':getattr(env,'_recheck_raw',[])})+'\n')
            raise
        env=HOLDER[-1];assert len(r['trace'])==len(env._recheck_world_rng_sha)
        seed=r['seed'];path=OUT/'reset_states'/f'{seed}_{env._recheck_reset_sha}.json';path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            import os
            tmp=path.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(env._recheck_reset_state,sort_keys=True,separators=(',',':'))+'\n');os.replace(tmp,path)
        r['reset_semantic_sha256']=env._recheck_reset_sha;r['reset_state_path']=str(path.relative_to(OUT));r['balance_calls']=env._recheck_balance_calls;r['stable_reorders']=env._recheck_reorders
        scheduler=random.Random(r['choice_seed']);cursor=0
        for decision in r['decisions']:
            scheduler.random();scheduler_sha=sha(scheduler.getstate())
            for tr in r['trace'][cursor:cursor+decision['response']['native_steps']]:tr['selector_rng_sha256']=scheduler_sha
            cursor+=decision['response']['native_steps']
        assert cursor==len(r['trace'])
        for i,tr in enumerate(r['trace']):tr['world_rng_sha256']=env._recheck_world_rng_sha[i];tr['observation_sha256']=env._recheck_obs_sha[i]
        HOLDER.clear();return r
    CACHE=(tracked_episode,b.original_methods,b.graph);return CACHE
