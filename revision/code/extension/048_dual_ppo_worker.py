"""Explicitly gated production cell or isolated pilot checkpoint; no bare writer."""
import argparse,json,os,shutil,sys,time
from pathlib import Path
from dual_ppo_runtime import guard,save,fatal,priority_proof

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--production',action='store_true');p.add_argument('--root',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=(2026111801,2026111802),required=True)
    p.add_argument('--priority',choices=('ABCDE','BACDE'),required=True);p.add_argument('--cap',type=int,required=True)
    p.add_argument('--cache',type=Path,required=True);p.add_argument('--lock',type=Path,required=True)
    p.add_argument('--receipt',type=Path,required=True);p.add_argument('--owner-pid',type=int)
    p.add_argument('--pilot-checkpoint',type=Path);p.add_argument('--pilot-output',type=Path)
    a=p.parse_args();root=a.root.resolve()
    if a.production:
        if a.pilot_checkpoint or a.pilot_output or a.owner_pid!=os.getppid():p.error('Production requires its live coordinator parent')
        parent_arguments=Path(f'/proc/{a.owner_pid}/cmdline').read_bytes().split(b'\0')
        coordinators=(root/'dual_stages.py',root/'dual_stages_work_conserving.py')
        if not any(str(path).encode() in parent_arguments for path in coordinators):p.error('Wrong coordinator parent')
        if a.cap not in range(64,2561,64):p.error('Unregistered production cap')
    elif not (a.pilot_checkpoint and a.pilot_output):p.error('No writer without --production or isolated --pilot-checkpoint/--pilot-output')
    priority_proof(root)
    import fcntl
    cell_lock=root/'dual_runtime'/f'{a.priority}_{a.seed}.lock';cell_lock.parent.mkdir(parents=True,exist_ok=True)
    with cell_lock.open('a+') as ownership:
        fcntl.flock(ownership,fcntl.LOCK_EX|fcntl.LOCK_NB)
        import torch
        torch.set_num_threads(8);torch.set_num_interop_threads(2);torch.cuda.set_per_process_memory_fraction(.42)
        sys.path.insert(0,str(root));import stages as s
        from prefix_cache_runtime import install
        ppo=s.ppo;ppo.CONTROLLER_SEEDS=s.SEEDS;ppo._load_r2_bc_identity=s.sampler_loader;ppo.DEVELOPMENT_WORLD_BASE=25100000
        assert (ppo.PPO_WORKERS,ppo.PPO_ROLLOUT_STEPS,ppo.PPO_MICROBATCH_WORKERS,ppo.PPO_EPOCHS,ppo.PPO_MICROSTEPS_PER_ROLLOUT)==(16,256,2,4,32)
        def frontier(achieved):return next((c for c in a.priority if int(achieved.get(s.bc.TEACHER_TARGETS[c],0))<=0),None)
        ppo._frontier_target=lambda achieved:frontier(dict(zip(ppo.CANONICAL_ACHIEVEMENT_IDS,achieved)))
        s.patch_ppo(ppo,a.priority);install(ppo,a.cache)
        from collector_transport_admission import load_and_build
        transport_proof=None
        transport=load_and_build(root,ppo,a.cap)
        if transport is not None:
            optimized_collect_rollout,transport_proof=transport
            ppo._collect_rollout=optimized_collect_rollout
        if transport_proof is not None:
            print(json.dumps({'event':'COLLECTOR_TRANSPORT_ACTIVE','seed':a.seed,
                'priority':a.priority,'cap':a.cap,'candidate_sha256':transport_proof['candidate_sha256']}),flush=True)
        if not a.production:
            out=a.pilot_output.resolve()
            if root not in out.parents or 'pilot' not in str(out.relative_to(root)).lower():p.error('Pilot output must be isolated')
            out.mkdir(parents=True,exist_ok=False);cp=out/'ppo_latest.pt';shutil.copy2(a.pilot_checkpoint,cp)
            ppo._checkpoint_path=lambda output_root,controller_seed:cp
        ppo.PPO_ROLLOUTS=a.cap;ppo.PPO_STEPS_PER_CONTROLLER=a.cap*4096
        from gru_graph_admission import load_adapter
        gru_graph_adapter=load_adapter(root,a.cap,torch,a.lock)
        ppo.recurrent_ppo_update=gru_graph_adapter.wrap(ppo.recurrent_ppo_update) if gru_graph_adapter is not None else ppo.recurrent_ppo_update
        phases=[];ppo.recurrent_ppo_update=guard(ppo.recurrent_ppo_update,torch,a.lock,phases)
        start=time.perf_counter()
        try:
            try:
                result=ppo._run_controller(controller_seed=a.seed,output_root=root/a.priority,resume=True,device=torch.device('cuda'))
            finally:
                if gru_graph_adapter is not None:gru_graph_adapter.close()
            save(a.receipt,{'passed':True,'seed':a.seed,'priority':a.priority,'cap':a.cap,'phases':phases,
                'elapsed_seconds':time.perf_counter()-start,'optimizer_steps':result['optimizer_steps'],
                'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_gpu_reserved_bytes':torch.cuda.max_memory_reserved(),
                'collector_transport':transport_proof,
                'gru_graph_update':gru_graph_adapter.proof if gru_graph_adapter is not None else None,
                'production':a.production,'checkpoint':result['checkpoint']})
        except BaseException as exc:fatal(a.lock,exc)

if __name__=='__main__':main()
