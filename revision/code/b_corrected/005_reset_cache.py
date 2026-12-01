from collections import OrderedDict
from copy import deepcopy
import numpy as np
import eval_selector22 as e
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
