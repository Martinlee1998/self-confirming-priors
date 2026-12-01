"""CPU environment shards with shared public observation tensors and CUDA inference."""
from collections import deque
import ctypes
import multiprocessing as mp
from multiprocessing.connection import wait
import os
import time
import traceback

import numpy as np
from engine import e, torch
from persistent import PersistentEpisode


FIELDS = {
    'pixels': (np.uint8,(64,64,3)),
    'hud16': (np.float32,(16,)),
    'achieved22': (np.float32,(22,)),
    'prev_action': (np.int64,()),
    'prev_observable_achievement_delta': (np.float32,(22,)),
    'ego_delta': (np.float32,(2,)),
    'facing': (np.float32,(2,)),
    'episode_boundary': (np.bool_,()),
    'target_onehot22': (np.float32,(22,)),
    'normalized_target_age': (np.float32,()),
}
assert set(FIELDS)==e.ACTOR_FIELDS


def views(buffers,n):
    return {k:np.frombuffer(buffers[k],dtype=d).reshape((n,*dims)) for k,(d,dims) in FIELDS.items()}


def worker(conn,buffers,slots):
    observations=views(buffers,slots)
    envs={}

    def observation(slot,ep):
        data=ep.actor_input()
        for name,v in data.items():
            observations[name][slot]=v

    try:
        while True:
            kind,payload=conn.recv()
            if kind=='quit':
                assert not envs
                return
            out=[]
            ready=[]
            begun=time.monotonic()
            if kind=='start':
                for slot,spec,soft in payload:
                    assert slot not in envs
                    seed,stream,arm,ordinal,graph,history,phase,*gate=spec
                    assert not gate or gate==['persistent_soft']
                    klass=PersistentEpisode if gate else e.Episode
                    ep=klass((seed,stream,arm,ordinal,e.GraphState.from_json(graph),history,phase),soft)
                    assert not ep.stop
                    envs[slot]=ep
                    observation(slot,ep)
                    ready.append(slot)
            elif kind=='step':
                for slot,action in payload:
                    ep=envs[slot]
                    ep.step(action)
                    if ep.stop:
                        out.append((slot,ep.result()))
                        del envs[slot]
                    else:
                        observation(slot,ep)
                        ready.append(slot)
            else:
                raise ValueError(kind)
            conn.send(('ok',ready,out,time.monotonic()-begun))
    except EOFError:
        return
    except BaseException:
        conn.send(('error',traceback.format_exc()))
    finally:
        conn.close()


class SharedPool:
    def __init__(self,workers,slots):
        """Construct before any CUDA activity, and reuse for all phase rounds."""
        if torch.cuda.is_initialized():
            raise RuntimeError('Start CPU shards before loading the CUDA model')
        ctx=mp.get_context('fork')
        self.slots=slots
        self.cores=sorted(os.sched_getaffinity(0))
        self.buffers={k:ctx.RawArray(ctypes.c_ubyte, slots*np.dtype(d).itemsize*int(np.prod(s,dtype=np.int64)))
                      for k,(d,s) in FIELDS.items()}
        self.observations=views(self.buffers,slots)
        self.pipes=[]
        self.processes=[]
        for _ in range(workers):
            parent,child=ctx.Pipe()
            proc=ctx.Process(target=worker,args=(child,self.buffers,slots),daemon=True)
            proc.start()
            child.close()
            self.pipes.append(parent)
            self.processes.append(proc)
        self.host=None

    def close(self):
        for pipe,process in zip(self.pipes,self.processes):
            if process.is_alive():
                try: pipe.send(('quit',None))
                except (BrokenPipeError,EOFError,ConnectionResetError): pass
            pipe.close()
        for p in self.processes:
            p.join(timeout=1.)
            if p.is_alive():
                p.terminate()
                p.join()

    @torch.inference_mode()
    def run(self,model,items,target_batch=None,coalesce_seconds=.002):
        """Each item is (immutable graph/history spec in JSON shape, lane soft edges)."""
        n=len(items)
        assert 0<n<=self.slots
        if self.host is None:
            self.host={k:torch.empty((1,self.slots,*x.shape[1:]),
                       dtype=torch.from_numpy(x).dtype,pin_memory=True) for k,x in self.observations.items()}
        n_workers=min(len(self.pipes),n)
        pipelines=self.pipes[:n_workers]
        assignments=[[] for _ in pipelines]
        for i,(spec,soft) in enumerate(items):
            assignments[i % n_workers].append((i,spec,soft))
        uniforms=np.stack([e.uniform_sequence(sp[0],sp[1],1,e.HORIZON) for sp,_ in items])
        step=np.zeros(n,dtype=np.int64)
        results=[None]*n
        pending=set()
        ready=set()
        started=time.monotonic()
        for conn,jobs in zip(pipelines,assignments):
            conn.send(('start',jobs))
            pending.add(conn)
        hidden=model.initial_hidden(n,device='cuda')
        target_batch=min(n,target_batch or n)
        done=ncalls=0
        wall_infer=wait_time=setup_cpu=step_cpu=0.
        startup=set(pipelines)
        while done<n:
            def receive(connections):
                nonlocal done,setup_cpu,step_cpu
                for conn in connections:
                    msg=conn.recv()
                    pending.remove(conn)
                    if msg[0]!='ok':
                        raise RuntimeError(msg[1])
                    _,slots,out,elapsed=msg
                    if conn in startup:
                        startup.remove(conn)
                        setup_cpu+=elapsed
                    else:
                        step_cpu+=elapsed
                    ready.update(slots)
                    for lane,r in out:
                        assert results[lane] is None and step[lane]==r['native_steps']
                        results[lane]=r
                        done+=1
            if not ready:
                assert pending
                t=time.monotonic()
                receive(wait(pending))
                wait_time+=time.monotonic()-t
            # Whole worker ownership: do not issue a second batch to a worker
            # until it has returned every slot from the earlier step command.
            if pending and len(ready)<target_batch:
                until=time.monotonic()+coalesce_seconds
                while pending and len(ready)<target_batch:
                    extra=wait(pending,timeout=max(0.,until-time.monotonic()))
                    if not extra:
                        break
                    receive(extra)
            if not ready:
                continue
            slots=np.asarray(sorted(ready),dtype=np.int64)
            ready.clear()
            t=time.monotonic()
            gpu={}
            for k,h in self.host.items():
                x=h[:,:len(slots)]
                np.take(self.observations[k],slots,axis=0,out=x.numpy()[0])
                gpu[k]=x.to('cuda',non_blocking=True)
            ix=torch.from_numpy(slots).to('cuda')
            out=e.policy_forward(model,gpu,hidden[ix])
            hidden[ix]=out['final_hidden']
            probs=out['policy_logits'][0].softmax(-1).cpu().numpy()
            actions=e.inverse_cdf(probs,uniforms[slots,step[slots]])
            wall_infer+=time.monotonic()-t
            step[slots]+=1
            ncalls+=1
            todo={}
            for slot,action in zip(slots,actions):
                todo.setdefault(pipelines[int(slot)%n_workers],[]).append((int(slot),int(action)))
            for pipe,jobs in todo.items():
                assert pipe not in pending
                pipe.send(('step',jobs))
                pending.add(pipe)
        assert not ready and not pending and int(step.sum())==sum(r['native_steps'] for r in results)
        elapsed=time.monotonic()-started
        return results,dict(actions=int(step.sum()),episodes=n,elapsed=elapsed,actions_per_second=int(step.sum())/elapsed,
                            gpu_batches=ncalls,mean_active_batch=float(step.sum()/ncalls),inference_wall=wall_infer,
                            coordinator_unready_wall=wait_time,reset_cpu_seconds_sum=setup_cpu,env_step_cpu_seconds_sum=step_cpu,
                            peak_cuda_allocated=torch.cuda.max_memory_allocated())
