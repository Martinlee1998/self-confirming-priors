"""Cross acquisition and evaluation maps on nine fixed native Crafter proposals."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import os
import sys
import time

N, ES, G = 'N_paired', 'ES_paired', 'G_paired'
ACQ = (42410000, 42510000)
TEST = (42411000, 42511000)
READ = lambda path: json.loads(path.read_bytes())
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
        def actor(checkpoint, seed):
            data = torch.load(checkpoint, weights_only=True, map_location='cpu')
            assert (data['seed'], data['completed_updates'], tuple(data['target_order'])) == (seed,4000,e.TARGETS)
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
        if a.fit == 41101001:
            assert a.smoke
            checkpoint = original
        else:
            checkpoint = a.fits/f'controller_{a.fit}'/'checkpoint.pt'
            model = actor(checkpoint,a.fit)
        identity = dict(fit=a.fit, smoke=a.smoke, checkpoint=sha(checkpoint), replay=replay,
                        training_updates=4000, kernel=sha(a.kernel), panel=sha(Path(__file__)),
                        slots=list(proposals), width=32, acquisition=ACQ, evaluation=TEST,
                        stream=0, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                        cudnn=torch.backends.cudnn.version(), matmul=torch.get_float32_matmul_precision())
        binding['commit'](a.out/'contract.json', json.loads(json.dumps(identity)))
        panel(a, run, proposals, binding)
    finally:
        pool.close()


def panel(a, run, proposals, binding):
    count = Counter()
    fingerprints = {}
    t = time.monotonic()
    def chunk(label, jobs):
        path = a.out/(label+'.jsonl.gz')
        resume = path.exists()
        raw = list(binding['rows'](path)) if resume else run([(spec, soft) for spec, soft, _ in jobs])
        for r, (sp,soft,tags) in zip(raw, jobs, strict=True):
            assert (r['seed'],r['stream'],r['arm'],r['ordinal'],r['phase']) == (*sp[:4],sp[6])
            assert r['graph_start']==sp[4]
            if resume:
                assert all(r[k]==v for k,v in tags.items())
            r.update(tags)
            binding['verify_schedule'](r,deepcopy(sp[5]),soft)
            ids = tuple(r[k] for k in ('reset_state_sha256','reset_rgb_sha256','decision_uniform_sha256','primitive_uniform_sha256'))
            assert fingerprints.setdefault(r['seed'],ids)==ids
            count[r['phase']] += 1
            count['actions'] += r['native_steps']
        if not resume:
            tmp = path.with_suffix(f'.{os.getpid()}.part')
            with gzip.open(tmp,'xt',encoding='utf8',compresslevel=2) as f:
                for r in raw:
                    f.write(binding['dump'](r)+'\n')
            tmp.replace(path)
        print(label,round(time.monotonic()-t,1),dict(count),flush=True)
        return raw
    def job(slot, bank, arm, k, graph, history, test=None):
        phase = 'acquisition' if test is None else 'frozen'
        seed = (ACQ[bank] if test is None else TEST[test])+k-1
        return ((seed,0,arm,k,graph,history,phase),proposals[slot][1],
                dict(fit=a.fit,proposal=slot,acq_bank=bank,test_bank=test))
    slots = list(proposals)[:2] if a.smoke else list(proposals)
    chains = {(s,b,arm):(proposals[s][0],{}) for s in slots for b in (0,1) for arm in (N,ES,G)}
    for k in range(1,3 if a.smoke else 65):
        jobs = [job(*key,k,g,h) for key,(g,h) in chains.items()]
        for key,r in zip(chains,chunk(f'acq_{k:03d}',jobs),strict=True):
            chains[key] = r['graph_end'],r['ES_history']
    graphs = {key:g for key,(g,_) in chains.items()}
    graphs.update({(s,None,'fixed'):proposals[s][0] for s in slots})
    for test in (0,1):
        for k in range(1,3 if a.smoke else 129):
            jobs = [job(*key,k,g,{},test) for key,g in graphs.items()]
            chunk(f'test{test}_{k:03d}',jobs)
    assert count['acquisition']==(24 if a.smoke else 3456)
    assert count['frozen']==(56 if a.smoke else 16128)
    binding['commit'](a.out/'complete.json',dict(count))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ae',required=True,type=Path)
    p.add_argument('--kernel',type=Path,required=True,help='code/r2/native22/native22.py')
    p.add_argument('--fits',required=True,type=Path)
    p.add_argument('--fit',required=True,type=int,choices=[41101001,*range(41101003,41101011)])
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--workers',type=int,default=5,choices=range(1,13))
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if not __debug__:
        raise SystemExit('Run with assertions enabled.')
    args.out.mkdir(parents=True,exist_ok=True)
    bind(args)
