"""Matched one-step scheduling on the initial B20 graph and the two K=64 snapshots."""
import argparse
from collections import Counter
from copy import deepcopy
import gzip
import os
from pathlib import Path
import sys
import time

import native22 as run
from native22 import e, torch, N, ES, READ, rows, commit, dump, b_runtime, graph_panel
from one_step import blockers, inverse, one_step


class Lookahead(e.Episode):
    def select(self):
        super().select()
        if not self.arm.startswith("one_step_") or self.stop:
            return
        assert not self.mutable and self.mode == "N" and not self.forced
        if not hasattr(self, "active"):
            self.active = blockers(self.provider.graph.to_json(), e.TARGETS)
        d = self.decisions[-1]
        choices, scores, fallback = one_step(self.active, self.mask, d["ordinary_support"])
        self.target = inverse(choices, d["target_uniform"])
        d.update(target=self.target, eligible_max=choices, new_unlocks=scores, fallback=fallback)


def check(r):
    run.verify_row(r)
    graph = e.GraphState.from_json(deepcopy(r["graph_start"]))
    provider = e.TargetProvider(graph, mutable=False)
    tu = e.uniform_sequence(r["seed"],r["stream"],0,e.DECISIONS)
    active = blockers(r["graph_start"], e.TARGETS)
    for j,d in enumerate(r["decisions"]):
        mask=d["mask"]
        support=[t for t,v in zip(e.TARGETS,provider.distribution(mask,0)) if v>0]
        assert support == d["ordinary_support"] and d["target_uniform"]==tu[j]
        assert inverse(support, tu[j]) == provider.select(mask,0,tu[j])
        if not r["arm"].startswith("one_step_"):
            assert d["target"] == provider.select(mask,0,tu[j])
            continue
        # Independent check: actually remove each candidate, then recompute roots.
        left={t for t in active if not mask[t]}
        roots=lambda u: {t for t in u if active[t].isdisjoint(u)}
        before = roots(left)
        assert not before or before == set(support)
        scores={t:len(roots(left-{t})-before) for t in support} if before else {}
        winners=[t for t in support if not scores or scores[t]==max(scores.values())]
        assert d["fallback"] == (not before) and d["new_unlocks"]==scores
        assert d["eligible_max"] == winners and d["target"]==inverse(winners,tu[j])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--batch",type=int,default=96)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    out=a.out.resolve()
    assert out.is_relative_to(run.HERE) and out!=run.HERE and not sys.flags.optimize
    assert 1 <= a.workers <= 12 and 1 <= a.batch <= 192
    actor, root, lock, props, digest = run.source("B",a.fit)
    snapshots={(r["stream"],r["arm"],r["cut"]):r["graph"]
               for r in READ(root/"frozen_graphs.json") if r["cut"] in (0,64)}
    arms={"initial":0, N:64, ES:64}
    assert set(snapshots)=={(s,k,c) for s in range(4) for k,c in arms.items()}
    assert (e.HORIZON,e.WINDOW,e.DECISIONS)==(1024,192,24)
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    e.Episode=Lookahead
    pool=run.bind_pool(run.CachedPool(a.workers,max(48,a.batch),max_reset_states=64))
    try:
        torch.cuda.set_per_process_memory_fraction(.13)
        model=graph_panel.TIMING.checkpoint(actor,20000)
        model.requires_grad_(False)
        policy=run.FixedWidthActor(model,32)
        commit(out/"contract.json",dict(mode="schedule_smoke" if a.smoke else "schedule",
                wave="B",fit=a.fit,checkpoint_sha256=digest,eval_chunk=a.batch,
                width=32,native_steps=1024,target_window=192,decision_limit=24,
                code_sha256={n:b_runtime.sha(run.HERE/n) for n in ("schedule22.py","one_step.py","native22.py")},
                target_order=list(e.TARGETS),training_updates=0,provider_calls=0,
                software=dict(torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
                cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                matmul_precision=torch.get_float32_matmul_precision(),
                cudnn_tf32=torch.backends.cudnn.allow_tf32,matmul_tf32=torch.backends.cuda.matmul.allow_tf32)))
        def evaluate(items):
            return pool.run(policy,items,coalesce_seconds=.002)[0]
        soft=props["pro_2"][1]
        def job(s,k,i,change):
            st=lock["streams"][s]
            assert st["id"]==s
            return ((st["evaluation_first"]+i,s,"one_step_"+k if change else k,i+1,
                     snapshots[s,k,arms[k]],{},"evaluation"),soft)
        refs={}
        for r in rows(root/"rows.jsonl.gz"):
            if (r["phase"]=="evaluation" and r["stream"]==0 and r["ordinal"]==1
                    and r["arm"] in arms and r["cut"]==arms[r["arm"]]):
                refs[r["arm"]]=r
            if len(refs)==3:
                break
        baseline=evaluate([job(0,k,0,False) for k in arms])
        checked=("seed","stream","ordinal","arm","reset_rgb_sha256","reset_state_sha256",
                 "primitive_uniform_sha256","decision_uniform_sha256","graph_start","graph_end",
                 "actions","first_hit_steps","decisions","stop_reason")
        for r in baseline:
            check(r)
            assert all(r[k]==refs[r["arm"]][k] for k in checked)
        commit(out/"replay.json",dict(exact=True,rows=len(baseline),checked=list(checked)))
        jobs=[job(s,k,i,True) for i in range(1 if a.smoke else 64)
              for s in range(1 if a.smoke else 4) for k in arms]
        t=time.monotonic()
        counts=Counter()
        for i in range(0,len(jobs),a.batch):
            path=out/f"schedule_{i//a.batch:04d}.jsonl.gz"
            batch=jobs[i:i+a.batch]
            result=list(rows(path)) if path.exists() else evaluate(batch)
            for r,(sp,_) in zip(result,batch,strict=True):
                assert (r["seed"],r["stream"],r["arm"],r["ordinal"],r["phase"])==(*sp[:4],sp[6])
                assert r["graph_start"]==sp[4]
                base=r["arm"].removeprefix("one_step_")
                meta=dict(wave="B",actor=actor,fit=a.fit,proposal="pro_2",initialization="raw",
                          cut=arms[base],source_arm=base)
                if path.exists(): assert all(r[k]==v for k,v in meta.items())
                r.update(meta)
                check(r)
                counts["actions"]+=r["native_steps"]
                counts["evaluation"]+=1
                counts["decisions"]+=len(r["decisions"])
                counts["changed"]+=sum(d["ordinary_support"]!=d["eligible_max"] for d in r["decisions"])
            if not path.exists():
                tmp=path.with_suffix(f".{os.getpid()}.part")
                with gzip.open(tmp,"xt",compresslevel=2,encoding="utf8") as f:
                    for r in result: f.write(dump(r)+"\n")
                tmp.replace(path)
            print(dump(dict(shard=path.name,elapsed=round(time.monotonic()-t,2),**counts)),flush=True)
        commit(out/"complete.json",dict(mode="schedule_smoke" if a.smoke else "schedule",
                                        wave="B",actor=actor,**counts))
    finally:
        pool.close()


if __name__=="__main__":
    main()
