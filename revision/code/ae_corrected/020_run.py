"""Run A's fixed native22 factorial grid, retaining all trajectory receipts."""
from argparse import ArgumentParser
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

from engine import COHORT, FITS, R2, SLOTS, e, model, proposal, receipt, torch
from shared_rollout import SharedPool
from persistent import kat
from audit_selector22 import verify_row

HERE=Path(__file__).resolve().parent
LOCK_SHA='abb12416e30e548633527cdb1605987820ff926ad5f3d6863916d864ee00e50b'


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def sha(p):
    with p.open('rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def records(p):
    with gzip.open(p,'rt',encoding='utf8') as f:
        return [json.loads(line) for line in f]


def write_records(p,rows):
    tmp=p.with_suffix('.partial')
    if tmp.exists():
        # Preserve an interrupted partial file; it is never read as evidence.
        tmp=tmp.with_suffix(f'.{time.time_ns()}.partial')
    with gzip.open(tmp,'xt',encoding='utf8',compresslevel=3) as f:
        for r in rows:
            f.write(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n')
    assert not p.exists()
    tmp.replace(p)


def init_at(slot,init):
    raw,projected,soft=proposal(slot)
    return e.new_graph(raw if init=='raw' else projected).to_json(),soft


def identity(slot,s,init,arm,depth):
    return dict(proposal=slot,stream=s,initialization=init,arm=arm,snapshot_depth=depth)


def job(slot,s,init,arm,depth,seed,ordinal,g,h):
    _,_,soft=proposal_data[slot]
    sp=(seed,s,arm,ordinal,g,h,'acquisition' if depth is None else 'frozen')
    if init=='persistent_soft':
        sp += ('persistent_soft',)
    return identity(slot,s,init,arm,depth),(sp,soft)


def execute(path,items,pool,m,fit,locked,reset_hashes):
    resumed=path.exists()
    if resumed:
        rs=records(path)
        cost=read(path.with_suffix('.cost.json'))
    else:
        branch=[entry[1] for entry in items]
        rs,cost=pool.run(m,branch,coalesce_seconds=locked['coalesce_ms']/1000)
    assert len(rs)==len(items)
    for r,(key,(sp,soft)) in zip(rs,items):
        assert (r['seed'],r['stream'],r['arm'],r['ordinal'],r['phase'])==(*sp[:4],sp[6])
        if not resumed:
            start=e.probabilities(e.GraphState.from_json(r['graph_start']))
            end=e.probabilities(e.GraphState.from_json(r['graph_end']))
            signed=[(a,b) for a,b in sorted(soft) if end[e.IDX[a],e.IDX[b]]>.5]
            numeric_start=[(a,b) for a,b in sorted(soft) if start[e.IDX[a],e.IDX[b]]>.5]
            r.update(key,fit=fit,numeric_active_soft_start=numeric_start,numeric_active_soft_end=signed,
                     enabled_soft_end=[] if key['initialization']=='persistent_soft' else signed,
                     newly_numeric_active_soft=[p for p in signed if p not in numeric_start],
                     gated_witness_beta_added=sum(w['beta_added'] for w in r['witnesses']
                         if key['initialization']=='persistent_soft' and tuple(w['edge']) in soft))
        assert all(r[k]==v for k,v in key.items()) and r['fit']==fit
        assert r['graph_start']==sp[4]
        # Archived count/updater check remains valid for the persistently gated
        # arms: it checks the numerical posterior, not the scheduling adapter.
        verify_row(r)
        shared=(r['reset_rgb_sha256'],r['reset_state_sha256'],
                r['primitive_uniform_sha256'],r['decision_uniform_sha256'])
        assert reset_hashes.setdefault((sp[1],sp[0]),shared)==shared
        if key['initialization']=='persistent_soft':
            assert not r['enabled_soft_end'] and all(d['probe'] is None for d in r['decisions'])
    assert cost['actions']==sum(r['native_steps'] for r in rs)
    if not resumed:
        # Commit the measured receipt first. An interrupted write of its raw
        # batch is never mistaken for a complete segment.
        cost_file=path.with_suffix('.cost.json')
        if cost_file.exists():
            cost_file.rename(cost_file.with_suffix(f'.{time.time_ns()}.unused.json'))
        receipt(cost_file,cost)
        write_records(path,rs)
        print(json.dumps(dict(fit=fit,batch=path.name,**cost)),flush=True)
    return rs,cost['actions']


def formal(out,fit,m,pool,locked,reset_hashes):
    out.mkdir(exist_ok=True)
    acquired={}
    configs=locked['arms']
    streams=locked['streams']
    contexts=[(slot,st,init,arm) for slot in SLOTS for st in streams
              for init,arms in configs.items() for arm in arms]
    key=lambda slot,st,init,arm:(slot,st['id'],init,arm)
    initial={key(*c):init_at(c[0],c[2])[0] for c in contexts}
    ongoing={k:(g,{}) for k,g in initial.items()}
    learners=[c for c in contexts if c[3]!='fixed']
    counts=Counter()
    for depth in range(1,locked['acquisition_worlds']+1):
        items=[]
        for c in learners:
            slot,st,init,arm=c
            g,h=ongoing[key(*c)]
            items.append(job(slot,st['id'],init,arm,None,st['acquisition_first']+depth-1,depth,g,h))
        rows,actions=execute(out/f'acq_{depth:03d}.jsonl.gz',items,pool,m,fit,locked,reset_hashes)
        counts.update(acquisition=len(rows),actions=actions)
        for c,r in zip(learners,rows):
            ongoing[key(*c)]=r['graph_end'],r['ES_history']
        if depth in locked['snapshots']:
            acquired[depth]={k:g for k,(g,_) in ongoing.items()}
            snap={':'.join(map(str,k)):g for k,g in acquired[depth].items()}
            p=out/f'snapshot_{depth:02d}.json'
            if p.exists():
                assert read(p)==snap
            else:
                receipt(p,snap)
    # Fixed eval rows are materialized once at snapshot 0. Neither snapshot
    # nor persistent gates duplicate that known shared projected baseline.
    jobs=[]
    for j in range(locked['evaluation_worlds']):
        for slot,st,init,arm in contexts:
            c=(slot,st,init,arm)
            depths=(0,) if arm=='fixed' else locked['snapshots']
            for depth in depths:
                g=initial[key(*c)] if depth==0 else acquired[depth][key(*c)]
                jobs.append(job(slot,st['id'],init,arm,depth,st['evaluation_first']+j,j+1,g,{}))
    width=locked['batched_max_worlds']
    for pos in range(0,len(jobs),width):
        rows,actions=execute(out/f'eval_{pos//width:03d}.jsonl.gz',jobs[pos:pos+width],pool,m,fit,locked,reset_hashes)
        counts.update(evaluation=len(rows),actions=actions)
    assert {k:counts[k] for k in ('acquisition','evaluation')}=={
        k:locked['physical_episodes'][k]//2 for k in ('acquisition','evaluation')}
    p=out/'complete.json'
    if p.exists():
        assert read(p)==counts
    else:
        receipt(p,counts)
    return counts


def main():
    global proposal_data
    p=ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--engineering',type=Path,required=True)
    p.add_argument('--workers',type=int,default=9)
    args=p.parse_args()
    t=time.monotonic()
    out=args.out.resolve()
    assert out.parent==HERE and out.name.startswith('formal')
    engineering=read(args.engineering)
    assert engineering['engineering_only'] and engineering['persistent_gate_KAT']['passed']
    assert engineering['trajectory_exact_matches']==24
    q=HERE/'lock.json'
    assert sha(q)==LOCK_SHA
    locked=read(q)
    assert (e.HORIZON,e.WINDOW,e.DECISIONS)==tuple(locked['caps'][k] for k in ('native_steps','target_window','decisions'))
    assert tuple(locked['fits'])==FITS and tuple(locked['fixed_proposal_slots'])==SLOTS
    parsed=COHORT/'parsed'
    assert {p.stem for p in parsed.glob('*.json')}==set(SLOTS)
    proposal_data={slot:proposal(slot) for slot in SLOTS}
    cohort=read(COHORT/'analysis.json')
    assert cohort['complete'] and {r['id'] for r in cohort['slots'] if r['eligible']}==set(SLOTS)
    assert all(read(parsed/f'{r["id"]}.json')==r['parsed_prior'] for r in cohort['slots'])
    gate=kat()
    receipt(out/'contract.json',dict(lock_sha256=LOCK_SHA,engineering_sha256=sha(args.engineering),
        source_sha256={f.name:sha(f) for f in [Path(__file__),HERE/'shared_rollout.py',HERE/'persistent.py',HERE/'engine.py',
                                    R2/'eval_selector22.py',R2/'neural22.py',R2/'audit_selector22.py']},
        fixed_proposals_sha256={s:sha(parsed/f'{s}.json') for s in SLOTS},persistent_gate_KAT=gate)) if not (out/'contract.json').exists() else None
    assert read(out/'contract.json')['lock_sha256']==LOCK_SHA
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pool=SharedPool(args.workers,locked['batched_max_worlds'])
    torch.cuda.set_per_process_memory_fraction(.24)
    reset_hashes={}
    total=Counter()
    try:
        for fit in FITS:
            m,digest=model(fit)
            p=out/f'checkpoint_{fit}.json'
            if p.exists():
                assert read(p)=={'sha256':digest}
            else:
                receipt(p,{'sha256':digest})
            total.update(formal(out/str(fit),fit,m,pool,locked,reset_hashes))
            del m
        assert total['acquisition']+total['evaluation']==locked['physical_episodes']['total']
        assert len(reset_hashes)==2*(locked['acquisition_worlds']+locked['evaluation_worlds'])
        receipt(out/'complete.json',dict(total,wall_seconds=time.monotonic()-t,matched_world_keys=len(reset_hashes)))
    except BaseException:
        receipt(out/f'failed_{time.time_ns()}.json',{'traceback':traceback.format_exc()})
        raise
    finally:
        pool.close()


if __name__=='__main__':
    main()
