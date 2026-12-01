"""Optional new-cohort backend: deterministic native reset-template cloning."""
from functools import partial
import shared_rollout
from engine import e
from reset_cache import ResetCache

_BASE_WORKER=shared_rollout.worker


def cached_worker(conn,buffers,slots,max_reset_states):
    old=e.StableEnv
    e.StableEnv=ResetCache(max_reset_states)
    try:
        _BASE_WORKER(conn,buffers,slots)
    finally:
        e.StableEnv=old


class CachedPool(shared_rollout.SharedPool):
    """Build before CUDA; never modify the external engine source or the template."""
    def __init__(self,workers,slots,max_reset_states=192):
        self.max_reset_states=max_reset_states
        old=shared_rollout.worker
        try:
            shared_rollout.worker=partial(cached_worker,max_reset_states=max_reset_states)
            super().__init__(workers,slots)
        finally:
            shared_rollout.worker=old
