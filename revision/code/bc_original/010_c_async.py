"""C-only worker adapter to the established native22 shared CUDA inference pool."""
from functools import partial
import traceback

import eval_selector22 as e
import torch
from reset_cache import ResetCache
import shared_rollout


def slot_order(specs):
    """Keep a timing pair in one reset-cache worker; restore public order later."""
    assert len(specs)==32
    if all(specs[i][:3]==specs[i+1][:3] and (specs[i][3],specs[i+1][3])==('now','defer')
           for i in range(0,32,2)):
        return tuple((i//4)*4+(0,2,1,3)[i%4] for i in range(32))
    assert all(x[1] is None and x[3]=='direct' for x in specs)
    return tuple(range(32))


def request_worker(conn, buffers, slots, timing, cache_limit):
    observations = shared_rollout.views(buffers, slots)
    assert timing.e is e and timing.H == e.HORIZON
    old = e.StableEnv
    e.StableEnv = ResetCache(cache_limit)
    live = {}

    def observe(i, episode):
        inputs = episode.actor_input()
        assert inputs.keys() == observations.keys()
        for k, v in inputs.items():
            observations[k][i] = v

    try:
        import time
        while True:
            verb, payload = conn.recv()
            if verb == 'quit':
                assert not live
                return
            started = time.monotonic()
            ready, ended = [], []
            if verb == 'start':
                for i, (seed, stream, source, target, method), inactive in payload:
                    assert stream == 0 and inactive is None and i not in live
                    ep = timing.Trial((seed, source, target, method))
                    assert ep.stop is None
                    live[i] = ep
                    observe(i, ep)
                    ready.append(i)
            elif verb == 'step':
                for i, action in payload:
                    ep = live[i]
                    ep.step(action)
                    if ep.stop is not None:
                        r = ep.result()
                        r['native_steps'] = len(ep.actions)  # local IPC accounting only
                        ended.append((i,r))
                        del live[i]
                    else:
                        observe(i,ep)
                        ready.append(i)
            else:
                raise ValueError(verb)
            conn.send(('ok',ready,ended,time.monotonic()-started))
    except EOFError:
        return
    except BaseException:
        conn.send(('error',traceback.format_exc()))
    finally:
        conn.close()
        e.StableEnv = old


class CRequestPool(shared_rollout.SharedPool):
    """Build before CUDA; two environment processes, one authoritative actor stream."""
    def __init__(self, timing, workers=2, slots=32, cache_limit=192):
        assert workers==2 and slots==32
        assert not torch.cuda.is_initialized()
        old=shared_rollout.worker
        try:
            shared_rollout.worker=partial(request_worker,timing=timing,cache_limit=cache_limit)
            super().__init__(workers,slots)
        finally:
            shared_rollout.worker=old

    def run_requests(self, model, specs, coalesce_seconds=.002):
        assert len(specs)==32 and all(p.dtype==torch.float32 for p in model.parameters())
        order=slot_order(specs)
        work=[((seed,0,source,target,method),None) for seed,source,target,method in (specs[i] for i in order)]
        packed,cost=self.run(model,work,coalesce_seconds=coalesce_seconds)
        outputs=[None]*len(specs)
        for i,row in zip(order,packed):
            outputs[i]=row
        for spec,row in zip(specs,outputs):
            assert (row['seed'],row['source'],row['target'],row['arm'])==spec
            assert row.pop('native_steps')==len(row['actions'])
        assert cost['actions']==sum(len(row['actions']) for row in outputs)
        return outputs,cost
