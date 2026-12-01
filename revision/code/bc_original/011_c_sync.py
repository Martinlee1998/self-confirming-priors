"""Parallel native C environment steps, with v2's exact collective CUDA columns."""
import time

import numpy as np

from c_async import CRequestPool
import eval_selector22 as e
import torch


class CSyncPool(CRequestPool):
    @torch.inference_mode()
    def run_requests(self, model, specs):
        n=len(specs)
        assert n==32 and len(self.pipes)==2 and all(p.dtype==torch.float32 for p in model.parameters())
        pair=all(specs[i][:3]==specs[i+1][:3] and (specs[i][3],specs[i+1][3])==('now','defer') for i in range(0,n,2))
        assert pair or all(x[1] is None and x[3]=='direct' for x in specs)
        # Placement of environment objects does not permute the CUDA slots.
        worker=[(i//2 if pair else i)%2 for i in range(n)]
        items=[[] for _ in self.pipes]
        for i,(seed,source,target,method) in enumerate(specs):
            items[worker[i]].append((i,(seed,0,source,target,method),None))
        draws=np.stack([e.uniform_sequence(s[0],0,1,e.HORIZON) for s in specs])
        steps=np.zeros(n,dtype=np.int64)
        result=[None]*n
        started=time.monotonic()

        def receive(peers):
            ready=set()
            cpu=0.
            for j in peers:
                packet=self.pipes[j].recv()
                if packet[0]!='ok':
                    raise RuntimeError(packet[1])
                _,active,done,seconds=packet
                ready.update(active)
                cpu+=seconds
                for lane,row in done:
                    assert result[lane] is None and row['native_steps']==steps[lane]
                    assert row.pop('native_steps')==len(row['actions'])
                    result[lane]=row
            return sorted(ready),cpu

        for pipe,jobs in zip(self.pipes,items):
            pipe.send(('start',jobs))
        active,setup=receive(range(len(self.pipes)))
        assert active==list(range(n))
        hidden=model.initial_hidden(n,device='cuda')
        calls=active_rows=0
        cpu=inference=0.
        while active:
            step_t=time.monotonic()
            assert hidden.shape[0]==len(active) and hidden.is_contiguous()
            # The collective barrier guarantees a complete same-step snapshot.
            # np.take, as np.stack in v2, constructs contiguous ordered rows.
            batch={k:torch.from_numpy(np.take(v,active,axis=0)[None]).to('cuda')
                   for k,v in self.observations.items()}
            assert all(v.shape[:2]==(1,len(active)) and v.is_contiguous() for v in batch.values())
            out=e.policy_forward(model,batch,hidden)
            hidden=out['final_hidden']
            p=out['policy_logits'][0].float().softmax(-1).cpu().numpy()
            actions=e.inverse_cdf(p,draws[active,steps[active]])
            inference+=time.monotonic()-step_t
            calls+=1
            active_rows+=len(active)
            commands={}
            for i,action in zip(active,actions):
                steps[i]+=1
                commands.setdefault(worker[i],[]).append((i,int(action)))
            for j,jobs in commands.items():
                self.pipes[j].send(('step',jobs))
            complete=active
            active,delta=receive(commands)
            cpu+=delta
            surviving=set(active)
            assert len(active)<=len(complete)
            assert all(result[i] is not None for i in complete if i not in surviving)
            if 0<len(active)<len(complete):
                locations=[j for j,i in enumerate(complete) if i in surviving]
                assert [complete[j]for j in locations]==active
                hidden=hidden.index_select(0,torch.as_tensor(locations,device='cuda'))
            else:
                assert not active or active==complete
        total=int(steps.sum())
        assert active_rows==total==sum(len(r['actions']) for r in result)
        assert all((r['seed'],r['source'],r['target'],r['arm'])==x for r,x in zip(result,specs))
        t=time.monotonic()-started
        return result,dict(actions=total,episodes=n,elapsed=t,actions_per_second=total/t,
                           forward_calls=calls,forward_rows=active_rows,inference_wall=inference,
                           reset_cpu_seconds_sum=setup,env_step_cpu_seconds_sum=cpu)
