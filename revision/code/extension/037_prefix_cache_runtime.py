"""Execution-only prefix action lookup; always fresh-replay the original Env."""
import json
import os
from pathlib import Path

import four_controller_ppo as original_ppo
from priority_overrides import PriorityEnvSlot

ENV_KEY='NEUCOM_PREFIX_CACHE_FILE'
_ORIGINAL_OPEN=original_ppo._open_full_chain_handoff
_CACHE=None
_CACHE_PATH=None
_CACHE_PID=None
_LOADS=0
_HITS=0
_MISSES=0

def _validate_cache(raw):
    assert raw['schema']=='original-development-prefix-actions/v1'
    expected={str(seed):list(range(25100000+100*i,25100000+100*i+32))
              for i,seed in enumerate((2026111801,2026111802))}
    assert original_ppo.PPO_DEVELOPMENT_BANK_SIZE==32
    assert raw['banks']==expected and raw['key_count']==64
    records=raw['keys'];assert len(records)==64
    worlds=[r['world'] for r in records]
    assert len(set(worlds))==64 and set(worlds)=={w for bank in expected.values() for w in bank}
    for r in records:
        assert r['status'] in ('ok','failed')
        if r['status']=='ok':
            assert isinstance(r['prefix_actions'],list) and r['prefix_actions']
            assert all(type(a) is int and 0<=a<17 for a in r['prefix_actions'])
        else:assert r['prefix_actions'] is None
    assert sorted(raw['failed_keys'])==sorted(r['world'] for r in records if r['status']=='failed')
    return {r['world']:r for r in records}

def _load_cache():
    global _CACHE,_CACHE_PATH,_CACHE_PID,_LOADS,_HITS,_MISSES
    path=Path(os.environ[ENV_KEY]).resolve()
    pid=os.getpid()
    if _CACHE_PID!=pid:
        _CACHE=None;_CACHE_PATH=None;_LOADS=0;_HITS=0;_MISSES=0
    if _CACHE is None:
        _CACHE=_validate_cache(json.loads(path.read_text()))
        _CACHE_PATH=path;_CACHE_PID=pid;_LOADS+=1
    elif path!=_CACHE_PATH:
        raise RuntimeError('Prefix cache path changed inside an active process')
    return _CACHE

def cache_info():
    cache=_load_cache()
    return {'pid':os.getpid(),'path':str(_CACHE_PATH),'key_count':len(cache),
            'load_count':_LOADS,'hits':_HITS,'misses_or_failed_keys':_MISSES}

def _cached_open_full_chain_handoff(*,world_seed,ordinal):
    global _HITS,_MISSES
    record=_load_cache().get(int(world_seed))
    if record is None or record['status']!='ok':
        # Preserve original planning/errors for foreign or failed keys; no replacement seed.
        _MISSES+=1
        return _ORIGINAL_OPEN(world_seed=world_seed,ordinal=ordinal)
    from experiments.alpagd_rl.formal_20260810.pc3_long_horizon.handoff import replay_prefix
    prefix=tuple(record['prefix_actions'])
    _HITS+=1
    # This is the original replay including every qualification check, not a snapshot restore.
    return replay_prefix(int(world_seed),prefix,ordinal=int(ordinal)),prefix

class CachedPriorityEnvSlot(PriorityEnvSlot):
    def __init__(self,world_seed,ordinal,stream,priority):
        # Runs in the actual forkserver/spawn child; parent mutation is not assumed inherited.
        _load_cache()
        original_ppo._open_full_chain_handoff=_cached_open_full_chain_handoff
        super().__init__(world_seed,ordinal,stream,priority)

def install(module,cache_path):
    assert module is original_ppo
    path=Path(cache_path).resolve()
    os.environ[ENV_KEY]=str(path)
    _load_cache()
    module.V10PPOEnvSlot=CachedPriorityEnvSlot
    return {'execution_only_prefix_cache':str(path),'keys':64,
            'worker_class':'prefix_cache_runtime.CachedPriorityEnvSlot',
            'fresh_replay':True,'parent_plan_function_modified':False}
