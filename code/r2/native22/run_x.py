"""Frozen one-step schedule, restoring only witnessed false additions (panel X)."""
import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
FITS = range(42110001,42110005)
ARMS = ("N_paired","ES_paired")
REAL = {(t,"place_stone") for t in ("collect_wood","place_table","make_wood_pickaxe","collect_stone")}
SUFFIX = "_drop_spurious"
CHECK = ("seed","stream","ordinal","arm","phase","reset_rgb_sha256","reset_state_sha256",
         "primitive_uniform_sha256","decision_uniform_sha256","graph_start","graph_end",
         "actions","first_hit_steps","decisions","stop_reason","native_steps")


def inputs(env, a, fit, info):
    kernel, read, e = env["run"], env["READ"], env["e"]
    actor, root, lock, props, digest = info
    assert actor==f"enriched_{fit}"
    source = a.native / f"S_{fit}"
    ordinary = a.native / f"I_{fit}"
    for directory in (source, ordinary):
        c=read(directory/"contract.json")
        assert c["fit"]==fit and c["checkpoint_sha256"]==digest
        assert (c["width"],c["native_steps"],c["target_window"],c["decision_limit"])==(32,1024,192,24)
        assert c["target_order"]==list(e.TARGETS)
    original=props["pro_2"][0]
    before={(r["stream"],r["arm"]):r["graph"] for r in read(root/"frozen_graphs.json")
            if r["cut"]==64 and r["arm"] in ARMS}
    fixed={(r["stream"],r["arm"]):r["graph"] for r in read(ordinary/"intervention_graphs.json")}
    refs={(r["stream"],r["source_arm"]):r for r in kernel.rows(source/"schedule_0000.jsonl.gz")
          if r["ordinal"]==1 and r["source_arm"] in ARMS}
    assert len(refs)==8 and len(before)==8
    edited={}
    for r in read(a.edges)["records"]:
        if r["actor"]!=actor or r["cut"]!=64: continue
        s,k=r["stream"],r["arm"]
        g=before[s,k]
        assert g==refs[s,k]["graph_start"]==fixed[s,k]
        assert original==fixed[s,"initial"] and (s,k) not in edited
        edges=[tuple(t) for t in r["drop_edges"]]
        assert len(set(edges))==len(edges) and REAL.isdisjoint(edges)
        for x,y in edges:
            j=e.IDX[x]*22+e.IDX[y]
            assert g["alpha"][j]>g["beta"][j] and original["alpha"][j]<=original["beta"][j]
        edited[s,k]=kernel.edit_graph(g,original,edges)
        assert edited[s,k]==fixed[s,k+SUFFIX]
    assert edited.keys()==before.keys()
    return before, edited, refs


def execute(env,a,fit,pool):
    kernel, e, torch = env["run"],env["e"],env["torch"]
    info=kernel.source("B",fit)
    actor, root, lock, props, digest=info
    before,edited,refs=inputs(env,a,fit,info)
    out=a.out/f"X_{fit}"
    out.mkdir(parents=True,exist_ok=True)
    commit,sha=kernel.commit,kernel.b_runtime.sha
    contract=dict(mode="schedule_drop_spurious",wave="B",fit=fit,checkpoint_sha256=digest,
        eval_chunk=96,width=32,native_steps=1024,target_window=192,decision_limit=24,
        edges_sha256=sha(a.edges),code_sha256={f.name:sha(f) for f in
        (Path(__file__),*(kernel.HERE/n for n in ("schedule22.py","native22.py","one_step.py")))},
        target_order=list(e.TARGETS),training_updates=0,provider_calls=0,
        software=dict(torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
            cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
            matmul_precision=torch.get_float32_matmul_precision(),
            cudnn_tf32=torch.backends.cudnn.allow_tf32,matmul_tf32=torch.backends.cuda.matmul.allow_tf32))
    commit(out/"contract.json",contract)
    model=kernel.graph_panel.TIMING.checkpoint(actor,20000).requires_grad_(False)
    policy=kernel.FixedWidthActor(model,32)
    def job(s,k,i,drop):
        seed=lock["streams"][s]["evaluation_first"]+i
        name="one_step_"+k+(SUFFIX if drop else "")
        g=(edited if drop else before)[s,k]
        return ((seed,s,name,i+1,g,{},"evaluation"),props["pro_2"][1])
    def evaluate(jobs):
        return pool.run(policy,jobs,coalesce_seconds=.002)[0]
    replay=evaluate([job(0,k,0,False) for k in ARMS])
    assert len(replay)==2
    for k,r in zip(ARMS,replay,strict=True):
        env["check"](r)
        diff=[t for t in CHECK if r[t]!=refs[0,k][t]]
        if diff: raise RuntimeError(f"Replay mismatch: {fit} {k} {diff}")
    commit(out/"replay.json",dict(source="S",stream=0,ordinal=1,arms=ARMS,
                                   exact=True,rows=2,checked=CHECK))
    print(f"{fit}: two S controls exact",flush=True)
    jobs=[job(s,k,i,True) for i in range(64) for s in range(4) for k in ARMS]
    counts=Counter()
    t=time.monotonic()
    for i in range(0,len(jobs),96):
        batch=jobs[i:i+96]
        path=out/f"lookahead_{i//96:04d}.jsonl.gz"
        result=list(kernel.rows(path)) if path.exists() else evaluate(batch)
        for r,(sp,_) in zip(result,batch,strict=True):
            assert (r["seed"],r["stream"],r["arm"],r["ordinal"],r["phase"])==(*sp[:4],sp[6])
            assert r["graph_start"]==r["graph_end"]==sp[4]
            k=r["arm"].removeprefix("one_step_").removesuffix(SUFFIX)
            meta=dict(wave="B",actor=actor,fit=fit,proposal="pro_2",initialization="raw",
                      cut=64,source_arm=k,intervention="drop_spurious")
            if path.exists(): assert all(r[key]==v for key,v in meta.items())
            r.update(meta)
            env["check"](r)
            counts["actions"]+=r["native_steps"]
            counts["evaluation"]+=1
            counts["decisions"]+=len(r["decisions"])
        if not path.exists():
            tmp=path.with_suffix(f".{os.getpid()}.part")
            with gzip.open(tmp,"xt",compresslevel=2,encoding="utf8") as f:
                for r in result: f.write(kernel.dump(r)+"\n")
            tmp.replace(path)
        print(f"{fit}: {counts['evaluation']}/512 {time.monotonic()-t:.1f}s",flush=True)
    assert counts["evaluation"]==512
    commit(out/"complete.json",dict(mode=contract["mode"],wave="B",actor=actor,**counts))


def main():
    if not __debug__: raise RuntimeError("Run without -O")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native",type=Path,required=True,help="Native22_records/native22")
    p.add_argument("--edges",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--fit",type=int,choices=FITS)
    p.add_argument("--workers",type=int,choices=range(1,13),default=6)
    p.add_argument("--ae",type=Path,help="v1.2.0 extracted numerical-control AE")
    p.add_argument("--b",type=Path,help="v1.2.0 extracted numerical-control B")
    a=p.parse_args()
    if bool(a.ae)!=bool(a.b): p.error("Specify both --ae and --b")
    a.native=a.native.resolve(strict=True)
    a.edges=a.edges.resolve(strict=True)
    a.out=a.out.resolve()
    if any(a.out.is_relative_to(d.resolve()) for d in (a.native,a.ae,a.b) if d):
        p.error("Keep the output separate from archived inputs")
    sys.dont_write_bytecode=True
    for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","NUMBA_NUM_THREADS"):
        os.environ[k]="1"
    if a.ae:
        if not a.fit: p.error("Use one --fit per invocation with --ae and --b")
        from portable import run22
        a.panel="S"
        entry,_,_=run22.bind(a)
        env=entry.__globals__
    else:
        import schedule22
        env=vars(schedule22)
    kernel, e, torch = env["run"],env["e"],env["torch"]
    assert (e.HORIZON,e.WINDOW,e.DECISIONS)==(1024,192,24)
    e.Episode=env["Lookahead"]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pool=kernel.bind_pool(kernel.CachedPool(a.workers,96,max_reset_states=64))
    try:
        torch.cuda.set_per_process_memory_fraction(.13)
        for fit in ([a.fit] if a.fit else FITS):
            execute(env,a,fit,pool)
    finally:
        pool.close()


if __name__=="__main__": main()
