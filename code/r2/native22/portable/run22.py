"""Run an R2 native panel from extracted v1.2.0 numerical-control archives."""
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
from types import SimpleNamespace

HERE = Path(__file__).resolve().parents[1]
N, ES, G = "N_paired", "ES_paired", "G_paired"
FOCAL = ("collect_stone", "place_stone")
INCOMING = {(x, "place_stone") for x in ("collect_wood","place_table","make_wood_pickaxe","collect_stone")}


def READ(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def public_source(ae, b, wave, fit, engine, validation):
    """Use the actual public contracts and their member names, not as-run paths."""
    e = engine.e
    if wave != "B":
        actor = str(fit)
        assert fit in engine.FITS
        root = ae / "numerical_control" / ("formal_" + wave) / actor
        contract = READ(root / "contract.json")
        assert (contract["wave"], contract["fit"], contract["fixed_cuda_width"]) == (wave,fit,32)
        path = ae / ("type_increment/lock.json" if wave=="A" else "api_validation/evaluation_lock.json")
        assert sha(path) == contract["lock_sha256"]
        lock = READ(path)
        proposals = {}
        proposal = engine.proposal if wave=="A" else validation.proposal
        for slot in lock["fixed_proposal_slots"]:
            member = path.parent / "parsed" / (slot+".json")
            assert sha(member) == contract["fixed_proposals_sha256"][slot]
            _, projected, soft = proposal(slot)
            proposals[slot] = e.new_graph(projected).to_json(), soft
        assert len(proposals)==(6 if wave=="A" else 9)
        assert (lock["acquisition_worlds"],lock["evaluation_worlds"])==(64,128)
        checkpoint = engine.R2 / f"controller_{actor}" / "checkpoint.pt"
        digest = contract["checkpoints_sha256"][actor]
    else:
        assert fit in range(42110001,42110005)
        actor = f"enriched_{fit}"
        root = b / "experiments/capacity/graph" / actor / "pro2"
        meta = READ(root/"start.json")
        manifest = READ(b/"numerical_control/registration.json")["manifest"]
        assert (meta["actor"],meta["prior"],meta["stage"],manifest["width"])==(actor,"pro2",20000,32)
        av = manifest["acquisition_maps_by_stream"]
        test = manifest["frozen_maps"]
        for xs in [*av.values(), test]:
            assert xs==list(range(xs[0],xs[0]+64))
        lock = dict(fixed_proposal_slots=["pro_2"],evaluation_worlds=64,snapshots=[16,64],
                    streams=[dict(id=s,acquisition_first=av[str(s)][0],evaluation_first=test[0])
                             for s in range(4)])
        raw, _, soft = engine.proposal("pro_2")
        assert READ(b/"runtime/priors/pro_2.json")["edge_priors"]==READ(
            ae/"type_increment/parsed/pro_2.json")["edge_priors"]
        initial = e.new_graph(raw).to_json()
        assert initial==meta["initial_graph"] and list(e.TARGETS)==meta["target_order"]
        proposals = {"pro_2": (initial, soft)}
        checkpoint = b / "experiments/capacity" / actor / "checkpoint_20000.pt"
        entries = (b/"MANIFEST.sha256").read_text().splitlines()
        digest, = [line.split()[0] for line in entries
                   if line.endswith("  "+checkpoint.relative_to(b).as_posix())]
    assert sha(checkpoint)==digest
    return (actor,root,lock,proposals,digest), checkpoint


def bind(a):
    """Bind the archived rollout kernel and the frozen R2 functions in memory."""
    ae,b = a.ae.resolve(strict=True), a.b.resolve(strict=True) if a.b else None
    os.environ["NATIVE22_R2"] = str(ae/"dependencies/round2/compute")
    os.environ["NATIVE22_COHORT"] = str(ae/"type_increment")
    sys.path[:0] = [str(ae/d) for d in ("type_increment","api_validation","numerical_runtime")]+[str(HERE)]
    import engine
    from engine import e, torch
    from audit_selector22 import verify_row
    from fixed_actor import FixedWidthActor, bind_pool
    from prefetch_pool import CachedPool
    import run_evaluation
    from one_step import one_step, blockers, inverse
    assert engine.R2.resolve()==ae/"dependencies/round2/compute"
    assert Path(e.__file__).resolve()==engine.R2/"eval_selector22.py"
    assert (e.HORIZON,e.WINDOW,e.DECISIONS,len(e.TARGETS))==(1024,192,24,22)
    wave = a.panel if a.panel in ("A","E") else "B"
    info, checkpoint = public_source(ae,b,wave,a.fit,engine,run_evaluation)

    def source(w,f):
        assert (w,f)==(wave,a.fit)
        return info

    def policy(actor, stage):
        assert str(actor)==info[0] and stage==(20000 if wave=="B" else 4000)
        d=torch.load(checkpoint,map_location="cpu",weights_only=True)
        assert (d["seed"],d["completed_updates"],tuple(d["target_order"]))==(a.fit,stage,e.TARGETS)
        model=e.make_model().eval()
        model.load_state_dict(d["model"],strict=True)
        return model.requires_grad_(False).cuda()

    # This is the same definition loader used by the archived 22-target kernel.
    # It loads no as-run scheduler, private runtime imports, or absolute paths.
    def definitions(filename,names,**bindings):
        path=HERE/filename
        namespace=dict(globals(),__file__=str(path),__name__=path.stem,e=e,torch=torch,
                       FixedWidthActor=FixedWidthActor,bind_pool=bind_pool,CachedPool=CachedPool,
                       verify_row=verify_row,source=source,b_runtime=SimpleNamespace(sha=sha),
                       graph_panel=SimpleNamespace(TIMING=SimpleNamespace(checkpoint=policy)),
                       engine=SimpleNamespace(proposal=engine.proposal,model=lambda fit:(policy(fit,4000),info[4])),
                       **bindings)
        e.bind_source(path,set(names.split()),namespace)
        return namespace

    env=definitions("native22.py","dump commit rows GatedEpisode verify_schedule replay_refs "
                    "recorded_check edit_graph interventions compute main")
    entry=env["main"]
    if a.panel=="S":
        entry=definitions("schedule22.py","Lookahead check main",run=SimpleNamespace(**env),
            one_step=one_step,blockers=blockers,inverse=inverse,rows=env["rows"],commit=env["commit"],
            dump=env["dump"])["main"]
    if a.panel=="Q":
        # The incoming-edge module installs its intervention function on its
        # module object. Keep that object and compute()'s globals identical.
        from types import ModuleType
        base=ModuleType("native22")
        base.__dict__.update(env)
        e.bind_source(HERE/"native22.py",{"compute"},vars(base))
        entry=definitions("bundle22.py","active bundle_graphs main",base=base,
                          edit_graph=env["edit_graph"],commit=env["commit"])["main"]
    return entry,wave,torch


def main():
    if not __debug__: raise RuntimeError("Use Python without -O")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ae",type=Path,required=True,help="Extracted AE numerical-control root")
    parser.add_argument("--b",type=Path,help="Extracted B numerical-control root")
    parser.add_argument("--panel",choices=list("AEBISQ"),required=True)
    parser.add_argument("--fit",type=int,required=True)
    parser.add_argument("--workers",type=int,default=1,choices=range(1,13))
    parser.add_argument("--edges",type=Path)
    parser.add_argument("--out",type=Path,required=True,help="Fresh output path below native22/")
    parser.add_argument("--smoke",action="store_true")
    a=parser.parse_args()
    if a.panel not in ("A","E") and not a.b: parser.error("B, I, S and Q require --b")
    if a.panel in ("I","Q") and not a.edges: parser.error("I and Q require --edges")
    out=a.out.resolve()
    if not out.is_relative_to(HERE) or out.exists(): parser.error("--out must be a new path below native22/")
    if any(out.is_relative_to(d.resolve()) for d in (a.ae,a.b) if d): parser.error("Keep output outside inputs")
    sys.dont_write_bytecode=True
    for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","NUMBA_NUM_THREADS"):
        os.environ[k]="1"
    entry,wave,torch=bind(a)
    argv=["--fit",str(a.fit),"--workers",str(a.workers),"--out",str(out)]
    if a.panel in ("S","Q"):
        if a.smoke: argv.append("--smoke")
    else:
        mode="smoke" if a.smoke else ("intervene" if a.panel=="I" else "g")
        argv=[mode,"--wave",wave,*argv]
    if a.panel in ("I","Q"): argv.extend(["--edges",str(a.edges.resolve(strict=True))])
    sys.argv=[str(Path(__file__).name),*argv]
    entry()
    assert READ(out/"replay.json")["exact"] and (out/"complete.json").is_file()
    with (out/"portable.json").open("x",encoding="utf8") as f:
        json.dump(dict(panel=a.panel,fit=a.fit,smoke=a.smoke,loader_sha256=sha(Path(__file__)),
                       torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                       peak_allocated_bytes=torch.cuda.max_memory_allocated()),f,indent=2)


if __name__=="__main__":
    main()
