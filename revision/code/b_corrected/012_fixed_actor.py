"""Constant-shape numerical coupling adapter for the registered [1,B,...] actor.

Only the policy's GPU microbatch shape changes. Worker scheduling, ready-slot
order, sampling, inputs to active slots and scatter ownership stay with the
unmodified SharedPool. Never train or promote checkpoints through this class.
"""
import hashlib
import inspect
from pathlib import Path
import textwrap
import types

import torch


def bind_pool(pool):
    """Pin original coordinator bytes and replace one probability handoff.

    Softmax on the unpadded active-row geometry would leave this operation
    outside the fixed-shape protocol. Do not mutate its source or module.
    """
    import shared_rollout
    if type(pool).run is not shared_rollout.SharedPool.run:
        raise ValueError('Require the original coordinator')
    if hashlib.sha256(Path(shared_rollout.__file__).read_bytes()).hexdigest()!='cf63ff64d89ec504a0df10d5ff9dfc264ab7c602283d76f215a33064990c2d7e':
        raise ValueError('Coordinator source does not match the formal archive')
    source=textwrap.dedent(inspect.getsource(shared_rollout.SharedPool.run.__wrapped__))
    old="probs=out['policy_logits'][0].softmax(-1).cpu().numpy()"
    new="probs=out['fixed_probabilities'][0].cpu().numpy()"
    if source.count(old)!=1:
        raise ValueError('Coordinator probability handoff unexpectedly changed')
    loc={}
    exec(compile(source.replace(old,new),'<fixed-width-probability-handoff>','exec'),vars(shared_rollout),loc)
    pool.run=types.MethodType(loc['run'],pool)
    return pool


class FixedWidthActor:
    def __init__(self, actor, width):
        if width not in (32,128,192) or actor.training:
            raise ValueError('Requires an eval-mode actor and predeclared candidate width')
        self.actor=actor
        self.width=width
        self.buffers=None
        self.h=None

    def initial_hidden(self, *args, **kw):
        return self.actor.initial_hidden(*args,**kw)

    @torch.inference_mode()
    def __call__(self, *, hidden, **inputs):
        w=self.width
        n=hidden.shape[0]
        if n<1 or hidden.ndim!=2:
            raise ValueError('Empty or invalid hidden batch')
        if self.buffers is None:
            self.buffers={k:v.new_zeros((1,w,*v.shape[2:])) for k,v in inputs.items()}
            self.buffers['target_onehot5'][:,:,0]=1
            self.h=hidden.new_zeros((w,hidden.shape[1]))
        if set(inputs)!=set(self.buffers) or hidden.shape[1]!=self.h.shape[1]:
            raise ValueError('Input schema changed')
        logits=[]; states=[]; prob=[]
        for start in range(0,n,w):
            end=min(n,start+w)
            m=end-start
            for k,v in inputs.items():
                if v.shape[:2]!=(1,n) or v.dtype!=self.buffers[k].dtype:
                    raise ValueError((k,'Input shape or dtype changed'))
                self.buffers[k][:,:m].copy_(v[:,start:end])
            self.h[:m].copy_(hidden[start:end])
            # Inactive positions retain valid dummy or prior inputs, never
            # returned/scattered, no dummy environment step or RNG draw.
            out=self.actor(**self.buffers,hidden=self.h)
            logits.append(out['policy_logits'][:,:m])
            prob.append(out['policy_logits'][0].softmax(-1)[None,:m])
            states.append(out['final_hidden'][:m])
        if len(states)==1:
            return dict(final_hidden=states[0],policy_logits=logits[0],fixed_probabilities=prob[0])
        return dict(final_hidden=torch.cat(states,0),policy_logits=torch.cat(logits,1),
                    fixed_probabilities=torch.cat(prob,1))
