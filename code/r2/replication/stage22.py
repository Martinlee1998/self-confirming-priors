"""Repeat the crossed protocol at two checkpoints along each full-corpus training path."""
import argparse
import json
import os
from pathlib import Path
import sys
from cross22 import panel, ACQ, TEST, READ, sha, N, ES, G, deepcopy, gzip, time, Counter

def bind(a):
    ae = a.ae.resolve(strict=True)
    compute = ae/'dependencies/round2/compute'
    os.environ['NATIVE22_R2'] = str(compute)
    os.environ['NATIVE22_COHORT'] = str(ae/'type_increment')
    sys.path[:0] = [str(ae/d) for d in ('type_increment', 'api_validation', 'numerical_runtime')]
    from engine import e, torch
    from fixed_actor import FixedWidthActor, bind_pool
    from prefetch_pool import CachedPool
    from audit_selector22 import verify_row
    from run_evaluation import proposal
    assert Path(e.__file__).resolve() == compute/'eval_selector22.py'
    assert (e.HORIZON, e.WINDOW, e.DECISIONS, len(e.TARGETS)) == (1024,192,24,22)
    binding = dict(globals(), e=e, verify_row=verify_row)
    e.bind_source(a.kernel, set('dump commit rows GatedEpisode verify_schedule replay_refs recorded_check'.split()), binding)
    e.Episode = binding['GatedEpisode']
    ref = ae/'numerical_control/formal_E/41101001'
    contract = READ(ref/'contract.json')
    lock = ae/'api_validation/evaluation_lock.json'
    assert sha(lock) == contract['lock_sha256']
    proposals = {}
    for slot in READ(lock)['fixed_proposal_slots']:
        assert sha(lock.parent/'parsed'/(slot+'.json')) == contract['fixed_proposals_sha256'][slot]
        _, scores, soft = proposal(slot)
        proposals[slot] = e.new_graph(scores).to_json(), soft
    assert len(proposals)==9
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pool = bind_pool(CachedPool(a.workers, 96, max_reset_states=64))
    try:
        torch.cuda.set_per_process_memory_fraction(.16)
        def actor(checkpoint, seed, stage=4000):
            data = torch.load(checkpoint, weights_only=True, map_location='cpu')
            assert (data['seed'], data['completed_updates'], tuple(data['target_order'])) == (seed,stage,e.TARGETS)
            net = e.make_model().eval()
            net.load_state_dict(data['model'], strict=True)
            return FixedWidthActor(net.requires_grad_(False).cuda(), 32)
        def run(jobs):
            return pool.run(model, jobs, coalesce_seconds=.002)[0]
        original = compute/'controller_41101001/checkpoint.pt'
        assert sha(original) == contract['checkpoints_sha256']['41101001']
        model = actor(original,41101001)
        replay = binding['recorded_check'](run,'E',ref,proposals,0)
        print('Original actor replay:',replay)
        folder=a.fits/f'enriched_{a.fit}'
        checkpoint=folder/f'checkpoint_{a.stage}.pt'
        receipt=READ(folder/f'stage_{a.stage}.json')
        assert (receipt['seed'],receipt['updates'],receipt['corpus'],receipt['sha256'])==(a.fit,a.stage,'enriched',sha(checkpoint))
        model=actor(checkpoint,a.fit,a.stage)
        identity = dict(fit=a.fit, smoke=a.smoke, checkpoint=sha(checkpoint), replay=replay,
                        training_updates=a.stage, cross22=sha(Path(__file__).with_name('cross22.py')), kernel=sha(a.kernel), panel=sha(Path(__file__)),
                        slots=list(proposals), width=32, acquisition=ACQ, evaluation=TEST,
                        stream=0, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                        cudnn=torch.backends.cudnn.version(), matmul=torch.get_float32_matmul_precision())
        binding['commit'](a.out/'contract.json', json.loads(json.dumps(identity)))
        panel(a, run, proposals, binding)
    finally:
        pool.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ae',required=True,type=Path)
    p.add_argument('--kernel',type=Path,required=True,help='code/r2/native22/native22.py')
    p.add_argument('--fits',required=True,type=Path)
    p.add_argument('--fit',required=True,type=int,choices=range(42110001,42110005))
    p.add_argument('--stage',required=True,type=int,choices=(4000,20000))
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--workers',type=int,default=5,choices=range(1,13))
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if not __debug__:
        raise SystemExit('Run with assertions enabled.')
    args.out.mkdir(parents=True,exist_ok=True)
    bind(args)
