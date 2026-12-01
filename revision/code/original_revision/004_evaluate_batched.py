"""Batch frozen-policy requests across independent held-out environments."""
import concurrent.futures
import json
import queue
import threading
import time
import torch
import run_exposure as e

class BatchedPolicy:
    def __init__(self,model):
        self.model=model.eval();self.requests=queue.Queue();self.stop=False;self.error=None;self.batch_sizes=[]
        self.worker=threading.Thread(target=self.serve,daemon=True);self.worker.start()
    def eval(self):return self
    def initial_hidden(self,*args,**kwargs):return self.model.initial_hidden(*args,**kwargs)
    def __call__(self,**inputs):
        future=concurrent.futures.Future();self.requests.put((inputs,future));return future.result(timeout=600)
    def serve(self):
        with torch.no_grad():
            while not self.stop or not self.requests.empty():
                try:first=self.requests.get(timeout=.1)
                except queue.Empty:continue
                group=[first];deadline=time.monotonic()+.003
                while len(group)<16 and time.monotonic()<deadline:
                    try:group.append(self.requests.get(timeout=max(.0001,deadline-time.monotonic())))
                    except queue.Empty:break
                try:
                    inputs={k:torch.cat([g[0][k] for g in group],dim=0 if k=='hidden' else 1) for k in first[0]}
                    result=self.model(**inputs);self.batch_sizes.append(len(group))
                    for i,(_,future) in enumerate(group):
                        future.set_result({k:v[i:i+1] if k=='final_hidden' else v[:,i:i+1] for k,v in result.items()})
                except BaseException as error:
                    self.error=str(error)
                    for _,future in group:future.set_exception(error)
    def close(self):self.stop=True;self.worker.join()

def main():
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.10)
    assert (e.ROOT/'training_complete.json').exists()
    base=e.load_base();device=torch.device('cuda')
    for controller in [2026081911,2026081912]:
        for label in ['source','ABCDE','BACDE']:
            model=base._final_checkpoint_model(checkpoint=base._checkpoint(controller),controller_seed=controller,device=device)
            if label!='source':model.load_state_dict(torch.load(e.ROOT/'models'/str(controller)/label/'checkpoint.pt',map_location=device)['model'])
            proxy=BatchedPolicy(model);started=time.monotonic()
            def world_task(world):
                # Original evaluator sees a single independently stateful environment;
                # only its neural forward requests are pooled with other worlds.
                old=e.ROOT/'evaluation'/str(controller)/label/f'world_{world}.json'
                if old.exists():return
                rng=e.np.random.default_rng(e.np.random.SeedSequence([controller,world,20261118]));tu=rng.random(10001);au=rng.random(10001)
                _,hs=e.open_arm_handoffs(world,('O','N','ES'));arms={}
                try:
                    for arm in ['O','N','ES']:
                        graph=base._initial_eval_graph('O') if arm=='O' else base._initial_corrupt_graph()
                        arms[arm]=base._run_arm(model=proxy,handoff=hs[arm],provider=base.v11.TargetProvider(graph,mutable=arm!='O'),device=device,
                            target_uniforms=tu,action_uniforms=au,mode=arm,world=world,es_history={} if arm=='ES' else None,
                            selection_mode='ordinary' if arm=='O' else None)
                finally:
                    for h in hs.values():h.close()
                e.write(old,{'controller':controller,'label':label,'world':world,'arms':arms,
                    'scope':'independent per-world evidence diagnostic; not persistent 40-world acquisition chain','device':'cuda','batched_forward':True})
                print('EVAL',controller,label,world,{x:r['R'] for x,r in arms.items()},flush=True)
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
                    for f in concurrent.futures.as_completed([pool.submit(world_task,w) for w in range(21100001,21100017)]):f.result()
            finally:proxy.close()
            e.write(e.ROOT/'evaluation'/str(controller)/label/'batch_receipt.json',{'seconds':time.monotonic()-started,
                'forward_calls':len(proxy.batch_sizes),'mean_batch':sum(proxy.batch_sizes)/max(1,len(proxy.batch_sizes)),'max_batch':max(proxy.batch_sizes,default=0),'error':proxy.error})
            del model,proxy;torch.cuda.empty_cache()
    e.write(e.ROOT/'complete.json',{'status':'COMPLETE','models':6,'held_out_worlds_each':16,'arms_each':3})
if __name__=='__main__':main()
