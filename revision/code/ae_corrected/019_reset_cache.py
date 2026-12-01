"""Excluded engineering check of cloned native reset templates, not a formal runner mutation."""
from argparse import ArgumentParser
from collections import OrderedDict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from engine import e, receipt

ORIGINAL=e.StableEnv


class Clone:
    def __init__(self,env,obs):
        self.env=deepcopy(env)
        self.obs=np.asarray(obs).copy()

    def reset(self):
        assert self.obs is not None
        x=self.obs
        self.obs=None
        return x

    def __getattr__(self,name):
        return getattr(self.env,name)


class ResetCache:
    """Per-process LRU of actual seed-initialized, never-stepped native states."""
    def __init__(self,max_entries):
        assert max_entries>0
        self.data=OrderedDict()
        self.limit=max_entries
        self.hits=self.misses=0

    def __call__(self,seed):
        if seed in self.data:
            self.hits+=1
            self.data.move_to_end(seed)
        else:
            self.misses+=1
            env=ORIGINAL(seed=seed)
            obs=env.reset()
            self.data[seed]=(env,obs)
            if len(self.data)>self.limit:
                self.data.popitem(last=False)
        return Clone(*self.data[seed])


def main():
    p=ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    c=ResetCache(12)
    fresh=[]
    clone=[]
    native_steps=0
    for seed in range(42009880,42009888):
        t=time.monotonic()
        x=ORIGINAL(seed=seed)
        xx=x.reset()
        fresh.append(time.monotonic()-t)
        y=c(seed)
        yy=y.reset()
        t=time.monotonic()
        z=c(seed)
        zz=z.reset()
        clone.append(time.monotonic()-t)
        assert np.array_equal(xx,yy) and np.array_equal(xx,zz)
        key=e.reset_fingerprint(x,xx)
        assert key==e.reset_fingerprint(y,yy)==e.reset_fingerprint(z,zz)
        draws=e.uniform_sequence(seed,0,1,128)
        for u in draws:
            action=int(u*17)
            r,s,t=[env.step(action) for env in (x,y,z)]
            assert np.array_equal(r[0],s[0]) and np.array_equal(r[0],t[0])
            assert r[1:3]==s[1:3]==t[1:3]
            for k in ('inventory','achievements'):
                assert r[3][k]==s[3][k]==t[3][k]
            assert e.reset_fingerprint(x,r[0])==e.reset_fingerprint(y,s[0])==e.reset_fingerprint(z,t[0])
            native_steps+=1
            if r[2]:break
        again=c(seed)
        obs=again.reset()
        assert e.reset_fingerprint(again,obs)==key and np.array_equal(obs,xx)
    from statistics import median
    ans=dict(engineering_only=True,seeds=list(range(42009880,42009888)),equal_native_step_comparisons=native_steps,
             direct_reset_median_seconds=median(fresh),clone_median_seconds=median(clone),
             template_mutation=False,cache_hits=c.hits,cache_misses=c.misses)
    receipt(args.out,ans)
    print(json.dumps(ans),flush=True)


if __name__=='__main__':
    main()
