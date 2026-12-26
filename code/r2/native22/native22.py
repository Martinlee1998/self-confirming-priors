"""Paired native Crafter follow-up. Existing trajectories and checkpoints are read-only."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("R2_ARCHIVE", HERE/"archive")).resolve()
OLD = BASE / "neucom_20261120_incremental"
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
sys.dont_write_bytecode = True
sys.path[:0] = [str(OLD / d) for d in ("type_increment", "verification/fixed_width_coupling",
                                        "capacity_coupled_20261120", "capacity", "api_validation")]
import engine
from engine import e, torch
from fixed_actor import FixedWidthActor, bind_pool
from prefetch_pool import CachedPool
from reset_cache import ResetCache
from audit_selector22 import verify_row
import b_runtime
import graph_panel
import run_evaluation
import numpy as np

N, ES, G = "N_paired", "ES_paired", "G_paired"
FOCAL = ("collect_stone", "place_stone")
READ = lambda p: json.loads(p.read_text(encoding="utf8"))
def dump(x):
    return json.dumps(x, allow_nan=False, separators=(",", ":"))


def commit(p, data):
    if p.exists():
        assert READ(p) == data, f"Refuse incompatible resume: {p}"
        return
    q = p.with_suffix(f".{os.getpid()}.tmp")
    q.write_text(dump(data), encoding="utf8")
    q.replace(p)


def rows(p):
    with gzip.open(p, "rt", encoding="utf8") as src:
        for line in src:
            yield json.loads(line)


class GatedEpisode(e.Episode):
    def select(self):
        if self.mutable and self.arm == G:
            self.mode = "ES" if self.decisions else "N"
        super().select()
        if self.mutable and self.arm == G:
            # World-end bookkeeping remains ES even if there was only one query.
            self.mode = "ES"


def verify_schedule(r, hist, soft):
    """Replay selector choices independently of environment execution."""
    verify_row(dict(r, arm=ES) if r["arm"] == G else r)
    if r["phase"] != "acquisition":
        assert all(d["target"] in d["ordinary_support"] for d in r["decisions"])
        return
    prior = e.GraphState.from_json(deepcopy(r["graph_start"]))
    provider = e.TargetProvider(prior, mutable=True)
    masks, pairs, before = set(), set(), 0
    hits = r["first_hit_steps"]
    commits = iter(r["paired_commits"])
    pending = next(commits, None)
    u = e.uniform_sequence(r["seed"], r["stream"], 0, e.DECISIONS)
    for k, d in enumerate(r["decisions"]):
        while pending and pending["step"] <= d["start_step"]:
            for x, xs in hits.items():
                for y, ys in hits.items():
                    if xs < ys and before < ys <= pending["step"]:
                        prior.alpha[e.IDX[x]*22 + e.IDX[y]] += 1
                        prior.beta[e.IDX[y]*22 + e.IDX[x]] += 1
            before = pending["step"]
            pending = next(commits, None)
        mode = "N" if r["arm"] == N or (r["arm"] == G and k == 0) else "ES"
        target, probe, candidates, dist = e.choose(provider, d["mask"], float(u[k]), mode,
                                                   hist, r["ordinal"], masks, pairs, soft)
        assert d["target_uniform"] == u[k] and target == d["target"]
        assert dump(probe) == dump(d["probe"]) and dump(candidates) == dump(d["candidates"])
        assert d["ordinary_support"] == [t for t, v in zip(e.TARGETS, dist) if v > 0]
        if r["arm"] == G and k == 0:
            assert not probe and not masks and not pairs and target in d["ordinary_support"]


def source(wave, fit):
    if wave == "B":
        assert 42110001 <= fit <= 42110004
        actor = f"enriched_{fit}"
        root = OLD / "capacity_coupled_20261120/graph" / actor / "pro2"
        lock = dict(fixed_proposal_slots=["pro_2"], evaluation_worlds=64, snapshots=[16,64],
                    streams=[dict(id=i, acquisition_first=42130000+1000*i,
                                  evaluation_first=42140000) for i in range(4)])
        g, soft = graph_panel.initialize("pro2")
        original = READ(root / "start.json")
        assert g.to_json() == original["initial_graph"] and list(e.TARGETS) == original["target_order"]
        proposals = {"pro_2": (g.to_json(), soft)}
        digest = b_runtime.lineage(actor)["checkpoint_sha256"]
    else:
        assert fit in engine.FITS
        actor = str(fit)
        root = OLD / "coupled_replay_20261120" / ("formal_" + wave) / actor
        path = OLD / ("type_increment/lock.json" if wave == "A" else "api_validation/evaluation_lock.json")
        lock = READ(path)
        contract = READ(root / "contract.json")
        assert contract["lock_sha256"] == b_runtime.sha(path)
        digest = contract["launch_seal"]["checkpoints_sha256"][actor]
        prop = engine.proposal if wave == "A" else run_evaluation.proposal
        proposals = {}
        for slot in lock["fixed_proposal_slots"]:
            _, projected, soft = prop(slot)
            assert b_runtime.sha(Path(contract["cohort_path"]) / "parsed" / (slot+".json")) == contract["fixed_proposals_sha256"][slot]
            proposals[slot] = (e.new_graph(projected).to_json(), soft)
        assert len(proposals) == (6 if wave == "A" else 9)
        assert lock["acquisition_worlds"] == 64 and lock["evaluation_worlds"] == 128
    return actor, root, lock, proposals, digest


def replay_refs(wave, root, slot, stream):
    """First two acquisition worlds and a frozen test world; no outcome-based selection."""
    if wave == "B":
        files = [root / "rows.jsonl.gz"]
    else:
        files = [root / f"acq_{k:03d}.jsonl.gz" for k in (1,2)] + [root/"eval_000.jsonl.gz"]
    selected = {}
    for p in files:
        for r in rows(p):
            if r["stream"] != stream or r["arm"] not in (N,ES):
                continue
            if wave != "B" and (r["initialization"] != "projected" or r["proposal"] != slot):
                continue
            acq = r["phase"] == "acquisition"
            if acq and r["ordinal"] <= 2 or (not acq and r["ordinal"] == 1 and
                                                r.get("cut",r.get("snapshot_depth")) == 64):
                selected[acq,r["ordinal"],r["arm"]] = r
            if len(selected) == 6:
                break
    assert len(selected) == 6, list(selected)
    return selected


def recorded_check(run, wave, root, proposals, stream):
    slot = next(iter(proposals))
    ref = replay_refs(wave, root, slot, stream)
    initial, soft = proposals[slot]
    jobs = []
    expected = []
    for (acq,k,arm), r in sorted(ref.items()):
        if acq and k == 1:
            assert initial == r["graph_start"]
        hist = ref[True,k-1,arm]["ES_history"] if acq and k > 1 else {}
        jobs.append(((r["seed"], stream, arm, k, r["graph_start"], hist, r["phase"]), soft))
        expected.append(r)
    found = run(jobs)
    keys = ("seed","stream","arm","ordinal","phase","reset_state_sha256","reset_rgb_sha256",
            "primitive_uniform_sha256","decision_uniform_sha256","actions","first_hit_steps",
            "decisions","stop_reason","graph_start","graph_end","ES_history","paired_commits")
    for row, r in zip(found, expected, strict=True):
        bad = [key for key in keys if json.loads(dump(row[key])) != r[key]]
        if bad:
            raise ValueError(("Archived comparison failed; rerun matched controls",wave,r["seed"],r["arm"],bad))
    return dict(rows=len(found), exact=True, slot=slot, stream=stream,
                actions=sum(r["native_steps"] for r in found), checked=list(keys))


def edit_graph(graph, reference, edges, force=False):
    """Restore directed pairs to their initial scores, or activate one at 0.90."""
    result = deepcopy(graph)
    for a,b in edges:
        i=e.IDX[a]*22+e.IDX[b]
        assert a != b
        for key, value in (("alpha",9.0),("beta",1.0)):
            result[key][i] = value if force else reference[key][i]
    return result


def interventions(root, actor, initial, cuts, edgefile):
    frozen = {(r["stream"],r["arm"],r["cut"]):r["graph"] for r in READ(root/"frozen_graphs.json")}
    edges = {}
    if edgefile:
        for r in READ(edgefile)["records"]:
            if r["actor"] != actor or r["cut"] not in cuts:
                continue
            key = r["stream"],r["arm"],r["cut"]
            assert key not in edges
            edges[key] = [tuple(t) for t in r["drop_edges"]]
            assert len(edges[key]) == len(set(edges[key])) and FOCAL not in edges[key]
    _, projected, _ = engine.proposal("pro_2")
    soft_only = e.new_graph(projected).to_json()
    out = {}
    for s in range(4):
        assert initial == frozen[s,"initial",0]
        out[s,"initial",0] = initial
        out[s,"initial_plus_stone",0] = edit_graph(initial,initial,[FOCAL],True)
        out[s,"soft_only",0] = soft_only
        for arm in (N,ES):
            for cut in cuts:
                key = s,arm,cut
                g = frozen[key]
                out[key] = g
                # A learned graph with no active focal edge is its own paired control.
                i=e.IDX[FOCAL[0]]*22+e.IDX[FOCAL[1]]
                out[s,arm+"_restore_stone",cut] = (edit_graph(g,initial,[FOCAL])
                                                   if g["alpha"][i] > g["beta"][i] else deepcopy(g))
                if edgefile:
                    for a,b in edges[key]:
                        i=e.IDX[a]*22+e.IDX[b]
                        assert g["alpha"][i] > g["beta"][i] and initial["alpha"][i] <= initial["beta"][i]
                    out[s,arm+"_drop_spurious",cut] = edit_graph(g,initial,edges[key])
    return out


def compute(args, model, pool, out, source_info):
    actor, root, lock, proposals, digest = source_info
    if pool is None:
        e.StableEnv = ResetCache(32)
        compact,_ = b_runtime.bind_compact(b_runtime.ACTIVE, dict(np=np,torch=torch,time=time))
        def run(items):
            epis = [e.Episode((*sp[:4],e.GraphState.from_json(deepcopy(sp[4])),deepcopy(sp[5]),sp[6]),soft)
                    for sp,soft in items]
            return compact(model,epis,e)[0]
    else:
        def run(items):
            return pool.run(model,items,coalesce_seconds=.002)[0]
    smoke = args.mode == "smoke"
    refs = recorded_check(run,args.wave,root,proposals,0)
    commit(out/"replay.json",refs)
    print("Archive replay:",args.wave,actor,refs["rows"],"exact",flush=True)
    streams = lock["streams"][:1] if smoke else lock["streams"]
    slots = list(proposals)[:1] if smoke else list(proposals)
    phases = ("acquisition","evaluation" if args.wave=="B" else "frozen")
    counts = Counter()
    t = time.monotonic()
    def batch(name, records):
        path = out / (name+".jsonl.gz")
        done = path.exists()
        raw = list(rows(path)) if done else run([(sp,soft) for sp,soft,_ in records])
        for row,(sp,soft,meta) in zip(raw,records,strict=True):
            assert (row["seed"],row["stream"],row["arm"],row["ordinal"],row["phase"]) == (*sp[:4],sp[6])
            assert sp[4] == row["graph_start"]
            if done: assert all(row[k] == v for k,v in meta.items())
            row.update(meta)
            row["effective_initialization"] = "projected" if row["arm"] == "soft_only" else meta["initialization"]
            verify_schedule(row,deepcopy(sp[5]),soft)
            counts["actions"]+=row["native_steps"]
            counts[row["phase"]]+=1
        if not done:
            tmp = path.with_suffix(f".{os.getpid()}.part")
            with gzip.open(tmp,"xt",compresslevel=2,encoding="utf8") as f:
                for row in raw: f.write(dump(row)+"\n")
            tmp.replace(path)
        print(dump(dict(shard=name,elapsed=round(time.monotonic()-t,2),**counts)),flush=True)
        return raw
    def meta(slot,cut):
        return dict(actor=actor,fit=args.fit,wave=args.wave,proposal=slot,cut=cut,
                    initialization="raw" if args.wave=="B" else "projected")
    def evaluate(label, graphs, n):
        jobs=[]
        for j in range(n):
            for (slot,s,a,cut),graph in graphs.items():
                st=next(q for q in streams if q["id"]==s)
                jobs.append(((st["evaluation_first"]+j,s,a,j+1,graph,{},phases[1]),proposals[slot][1],meta(slot,cut)))
        for i in range(0,len(jobs),args.batch):
            batch(f"{label}_{i//args.batch:04d}", jobs[i:i+args.batch])
    if args.mode in ("smoke","g"):
        arms=[G] if not args.controls else [N,ES,G]
        chains={(slot,st["id"],arm):(proposals[slot][0],{}) for slot in slots for st in streams for arm in arms}
        snapshots={}
        for k in range(1,3 if smoke else 65):
            items=[]
            for (slot,s,arm),(graph,hist) in chains.items():
                st=next(q for q in streams if q["id"]==s)
                items.append(((st["acquisition_first"]+k-1,s,arm,k,graph,hist,phases[0]),proposals[slot][1],meta(slot,None)))
            for key,row in zip(chains,batch(f"acq_{k:03d}",items),strict=True):
                chains[key]=row["graph_end"],row["ES_history"]
                if k in ((2,) if smoke else lock["snapshots"]):
                    snapshots[(*key,k)]=row["graph_end"]
        commit(out/"g_snapshots.json",[dict(proposal=p,stream=s,arm=a,cut=k,graph=g)
                                        for (p,s,a,k),g in snapshots.items()])
        evaluate("eval",snapshots,1 if smoke else lock["evaluation_worlds"])
    if args.wave=="B" and args.mode in ("smoke","intervene"):
        gr=interventions(root,actor,proposals["pro_2"][0],args.cuts,args.edges)
        ge={("pro_2",s,a,k):g for (s,a,k),g in gr.items() if not smoke or s==0}
        commit(out/"intervention_graphs.json",[dict(stream=s,arm=a,cut=k,graph=g)
                                                for (_,s,a,k),g in ge.items()])
        evaluate("edit",ge,1 if smoke else 64)
    commit(out/"complete.json",dict(mode=args.mode, actor=actor, wave=args.wave,**counts))
    print("Complete",dict(counts), "peak_gpu_allocated",torch.cuda.max_memory_allocated(),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["smoke","g","intervene"])
    p.add_argument("--wave",choices=["A","E","B"],required=True)
    p.add_argument("--fit",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=0)
    p.add_argument("--batch",type=int,default=96)
    p.add_argument("--controls",action="store_true")
    p.add_argument("--edges",type=Path)
    p.add_argument("--cuts",type=int,nargs="+",default=[64],choices=[16,64])
    args=p.parse_args()
    assert not sys.flags.optimize and 0<=args.workers<=12 and 1<=args.batch<=192
    assert args.mode != "intervene" or args.wave=="B"
    assert len(args.cuts)==len(set(args.cuts))
    out=args.out.resolve()
    assert out.is_relative_to(HERE) and out!=HERE
    info=source(args.wave,args.fit)
    e.Episode = GatedEpisode
    assert (e.HORIZON,e.WINDOW,e.DECISIONS)==(1024,192,24) and len(e.TARGETS)==22
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pool=bind_pool(CachedPool(args.workers,max(args.batch,48),max_reset_states=64)) if args.workers else None
    try:
        torch.cuda.set_per_process_memory_fraction(.13)
        model=graph_panel.TIMING.checkpoint(info[0],20000) if args.wave=="B" else engine.model(args.fit)[0]
        model.requires_grad_(False)
        out.mkdir(parents=True, exist_ok=True)
        commit(out/"contract.json",dict(mode=args.mode, fit=args.fit, wave=args.wave,
                software=dict(torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
                  cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                  matmul_precision=torch.get_float32_matmul_precision(),
                  cudnn_tf32=torch.backends.cudnn.allow_tf32,matmul_tf32=torch.backends.cuda.matmul.allow_tf32),
                checkpoint_sha256=info[4],width=32,native_steps=1024,target_window=192,decision_limit=24,
                slots=list(info[3]),streams=info[2]["streams"],control_reacquisition=args.controls,
                cuts=args.cuts,eval_chunk=args.batch,code_sha256=b_runtime.sha(Path(__file__)),
                edges_sha256=b_runtime.sha(args.edges) if args.edges else None,
                training_updates=0,provider_calls=0,target_order=list(e.TARGETS)))
        compute(args,FixedWidthActor(model,32),pool,out,info)
    finally:
        if pool: pool.close()


if __name__=="__main__":
    main()
