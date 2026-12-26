"""Offline paired analysis of the native 22-target panels and archived controls.

Usage: python -B reduce22.py --wave B [--wave A --wave E]
Reads the two numerical-control ZIPs directly, never the superseded executions.
"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from itertools import product
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from one_step import blockers, inverse, one_step

HERE = Path(__file__).resolve().parent
RECORDS = HERE.parents[2] / "outputs/r2/native22"
EVIDENCE = HERE.parents[3] / "release_assets"
F, N, E, G = "fixed", "N_paired", "ES_paired", "G_paired"
STONE, PLACE = "collect_stone", "place_stone"
FP = ["reset_state_sha256", "reset_rgb_sha256", "decision_uniform_sha256", "primitive_uniform_sha256"]
COLS = ("coverage192", "coverage", "cow", "stone", "placement", "requests", "requested",
        "requests192", "placement192", "steps", "decisions")
POST = ("initial_plus_stone", "soft_only") + tuple(
    a+suffix for a in (N,E) for suffix in ("_restore_stone","_drop_spurious"))
BLOCK = tuple((x,PLACE) for x in ("collect_wood","place_table","make_wood_pickaxe",STONE))
QT = tuple(a+suffix for a in (N,E) for suffix in ("_restore_incoming","_restore_incoming_drop_spurious"))
LA = ("one_step_initial", "one_step_N_paired", "one_step_ES_paired")
READ = lambda file: json.loads(file.read_bytes())


def panel(w):
    fits = range(42110001,42110005) if w=="B" else range(41101001,41101003)
    slots = ["pro_2"] if w=="B" else ["1","2","3"]+["pro_"+str(i+1) for i in range(3 if w=="A" else 6)]
    streams = range({"A":2, "B":4, "E":1}[w])
    return list(fits), slots, list(streams), 64 if w=="B" else 128, [64] if w=="E" else [16,64]


def seed0(w, stream, acq):
    if w == "B": return 42130000+1000*stream if acq else 42140000
    return (42010000+2000*stream if w=="A" else 42410000)+(0 if acq else 1000)


def checked(path, w, fit, mode):
    complete, manifest = READ(path/"complete.json"), READ(path/"contract.json")
    assert complete["mode"]==manifest["mode"]==("intervene" if mode=="bundle" else mode)
    assert (manifest["wave"],manifest["fit"])==(w,fit)
    assert (manifest["width"],manifest["native_steps"],manifest["target_window"],
            manifest["decision_limit"])==(32,1024,192,24)
    assert READ(path/"replay.json")["exact"] is True
    if mode=="intervene": assert manifest["cuts"]==[64]
    if mode=="bundle": assert manifest["cuts"]==[64] and manifest["intervention"]=="incoming_x_witnessed"
    return manifest


def data_paths(root, w, fit):
    out=[(root/f"{w}_{fit}", "g", ("acq","eval"))]
    if w=="B":
        out.extend([(root/f"I_{fit}", "intervene", ("edit",)),(root/f"S_{fit}", "schedule", ("schedule",)),
                    (root/f"Q_{fit}", "bundle", ("edit",))])
    return out


def records(z, root, w, fit):
    if w=="B":
        paths=[f"experiments/capacity/graph/enriched_{fit}/pro2/rows.jsonl.gz"]
    else:
        prefix=f"numerical_control/formal_{w}/{fit}/"
        paths=sorted(n for n in z.namelist() if n.startswith((prefix+"acq_",prefix+"eval_"))
                     and n.endswith(".jsonl.gz"))
    assert paths
    for name in paths:
        with z.open(name) as raw, gzip.GzipFile(fileobj=raw) as f:
            for line in f:
                r=json.loads(line)
                if w=="B":
                    assert r["actor"]==f"enriched_{fit}" and r["prior"]=="pro2"
                else:
                    assert r["fit"]==fit
                    if r["initialization"]!="projected" or r["arm"] not in (F,N,E): continue
                yield "old",r
    for path, mode, prefixes in data_paths(root,w,fit):
        counts=Counter()
        for prefix in prefixes:
            for file in sorted(path.glob(prefix+"_*.jsonl.gz")):
                with gzip.open(file,"rb") as f:
                    for line in f:
                        r=json.loads(line)
                        assert (r["wave"],r["fit"])==(w,fit)
                        assert r["initialization"]==("raw" if w=="B" else "projected")
                        counts[r["phase"]]+=1
                        counts["actions"]+=r["native_steps"]
                        yield mode,r
        done=READ(path/"complete.json")
        assert all(counts[k]==done.get(k,0) for k in ("acquisition","evaluation","frozen","actions"))


def outcomes(r):
    hits=r["first_hit_steps"]
    ds=r["decisions"]
    q=sum(d["target"]==PLACE for d in ds)
    return (sum(k<=192 for k in hits.values()),len(hits),int("eat_cow" in hits),int(STONE in hits),
            int(PLACE in hits),q,int(q>0),sum(d["target"]==PLACE and d["start_step"]<192 for d in ds),
            int(hits.get(PLACE,1025)<=192),r["native_steps"],len(ds))


def coupling(r, pool, audit):
    """Different requested targets can diverge. Identical target histories must agree."""
    actions=bytes(r["actions"])
    hits=r["first_hit_steps"]
    assert 0<len(actions)==r["native_steps"]<=1024 and len(hits)==r["coverage"]
    assert 1<=len(r["decisions"])<=24
    before=0
    node=pool
    for d in r["decisions"]:
        assert d["start_step"]==before and 0<d["end_step"]-before<=192
        assert all(v==(hits.get(k,1025)<=before) for k,v in d["mask"].items())
        stop=d["end_step"]
        segment=(actions[before:stop], d["target_uniform"], d["reason"], d["target_hit"],
                 tuple(sorted((k,v) for k,v in hits.items() if before<v<=stop)))
        if d["target"] in node:
            expected,node=node[d["target"]]
            assert segment==expected, ("controller or simulator drift",r["arm"],r["seed"],before)
            audit["repeated_command_prefixes"]+=1
            audit["repeated_prefix_actions"]+=stop-before
        else:
            node[d["target"]]=segment,{}
            node=node[d["target"]][1]
        before=stop
    assert before==len(actions)


def local_decisions(r, active, counter):
    """Local estimands on the *ordinary* rollout states, not the counterfactual panel."""
    for d in r["decisions"]:
        std=d["ordinary_support"]
        best, _, fallback=one_step(active,d["mask"],std)
        u=d["target_uniform"]
        assert inverse(std,u)==d["target"]
        counter["decisions"]+=1
        counter["fallback"]+=fallback
        counter["changed_distribution"]+=best!=std
        counter["changed_choice"]+=inverse(best,u)!=d["target"]
        if d["mask"][PLACE]: continue
        counter["placement_unfinished"]+=1
        if PLACE not in std:
            assert PLACE not in best
            counter["placement_unavailable"]+=1
            continue
        counter["placement_available"]+=1
        counter["placement_mass_ordinary"]+=1./len(std)
        counter["placement_mass_one_step"]+=(PLACE in best)/len(best)


def active_edge(graph, targets):
    return int(STONE in blockers(graph,targets)[PLACE])


def check_edits(graphs, targets, drops, soft, actor, audit):
    idx=lambda x,y: targets.index(x)*22+targets.index(y)
    ij=idx(STONE,PLACE)
    for s in range(4):
        orig=graphs["pro_2",s,F,0]
        assert not active_edge(orig,targets)
        for a in POST+QT:
            if a in ("soft_only","initial_plus_stone"):
                ref=orig
                which=soft if a=="soft_only" else [(STONE,PLACE)]
                values=(.1,9.9) if a=="soft_only" else (9.,1.)
                altered=graphs["pro_2",s,a,0]
            else:
                name=N if a.startswith(N) else E
                ref=graphs["pro_2",s,name,64]
                altered=graphs["pro_2",s,a,64]
                if a in QT:
                    which=[(x,PLACE) for x in blockers(ref,targets)[PLACE]-blockers(orig,targets)[PLACE]]
                    assert not which or set(which)==set(BLOCK)
                    if a.endswith("spurious"): which+=drops[actor,s,name]
                elif a.endswith("spurious"):
                    which=drops[actor,s,name]
                else:
                    which=[(STONE,PLACE)] if active_edge(ref,targets) else []
                values=None
                assert not set(BLOCK).intersection(drops[actor,s,name])
                for x,y in which:
                    assert x in blockers(ref,targets)[y] and x not in blockers(orig,targets)[y]
            expected=dict(ref)
            for j,key in enumerate(("alpha","beta")):
                expected[key]=ref[key].copy()
                for x,y in which:
                    i=idx(x,y)
                    expected[key][i]=values[j] if values is not None else orig[key][i]
            assert expected==altered, ("unplanned graph change", actor,s,a,ij)
            audit["checked_intervention_graphs"]+=1


def extract(z, root, w, fit, drops, soft, audit):
    _, slots, streams, n, cuts=panel(w)
    manifests=[checked(p,w,fit,m) for p,m,_ in data_paths(root,w,fit)]
    targets=manifests[0]["target_order"]
    assert len(set(targets))==22 and set(manifests[0]["slots"])==set(slots)
    assert len({r["checkpoint_sha256"] for r in manifests})==1
    assert all(r["target_order"]==targets for r in manifests)
    graphs, startgraphs, last={}, {}, {}
    rng, prefixes, frozen, controls={},defaultdict(dict),{},{}
    active, local, acquire={},defaultdict(Counter),defaultdict(Counter)
    old_edits=set()
    for origin,r in records(z,root,w,fit):
        acq=r["phase"]=="acquisition"
        assert acq or r["phase"]==("evaluation" if w=="B" else "frozen")
        arm=F if r["arm"]=="initial" else r["arm"]
        p=r.get("proposal","pro_2")
        s,k=r["stream"],r["ordinal"]
        cut=r.get("cut",r.get("snapshot_depth"))
        assert (p in slots and s in streams and 1<=k<=(64 if acq else n)
                and r["seed"]==seed0(w,s,acq)+k-1), (w,p,s,k,r["seed"])
        assert (cut is None)==acq
        fp=tuple(r[key] for key in FP)
        assert rng.setdefault((acq,s,k),fp)==fp, ("random inputs differ",w,p,s,k,arm)
        coupling(r,prefixes[acq,s,k],audit)
        audit[origin+"_"+("acquisition" if acq else "frozen")]+=1
        graph=r["graph_start"]
        assert origin!="g" or arm==G
        if acq:
            key=p,s,arm
            assert arm in (N,E,G)
            if k==1:
                assert startgraphs.setdefault((p,s),graph)==graph
                assert key not in last
            else:
                assert last[key]==(k-1,graph)
            last[key]=k,r["graph_end"]
            stats=acquire[key]
            ds=r["decisions"]
            attempts=sum(bool(d["probe"]) for d in ds)
            assert attempts==len(r["ES_pair_credits"])
            if arm==G: assert not ds[0]["probe"] and ds[0]["target"] in ds[0]["ordinary_support"]
            stats.update(worlds=1,decisions=len(ds),probes=attempts,first_probes=int(bool(ds[0]["probe"])),
                         credited=sum(c["discriminating"] for c in r["ES_pair_credits"]),
                         actions=r["native_steps"],coverage=r["coverage"])
            if k in cuts: graphs[p,s,arm,k]=r["graph_end"]
            continue
        assert not r["paired_commits"] and graph==r["graph_end"] and not any(d["probe"] for d in r["decisions"])
        if arm==F: assert graph==startgraphs[p,s] and cut==0
        if arm in (G,N,E): assert graph==graphs[p,s,arm,cut]
        if origin=="schedule":
            assert arm in LA and r["source_arm"]==arm.removeprefix("one_step_")
            label=F if arm==LA[0] else r["source_arm"]
            assert graph==graphs[p,s,label,cut]
        gkey=p,s,arm,cut
        assert graphs.setdefault(gkey,graph)==graph
        if gkey not in active: active[gkey]=blockers(graph,targets)
        key=(*gkey,k)
        if w=="B" and (arm==F or arm in (N,E) and cut==64):
            outcome=tuple(r[k] for k in ("actions","decisions","first_hit_steps","stop_reason","native_return"))
            if origin=="intervene":
                assert key not in old_edits and outcome==controls[key]
                old_edits.add(key)
                audit["exact_replayed_control_rows"]+=1
                continue
            controls[key]=outcome
            local_decisions(r,active[gkey],local[s,arm])
        if w=="B" and arm in POST+QT and cut==64:
            base_arm=N if arm.startswith(N) else E
            outcome=tuple(r[j] for j in ("actions","decisions","first_hit_steps","stop_reason","native_return"))
            if arm in POST and arm.endswith("_drop_spurious"): controls[key]=outcome
            if arm in QT or arm.endswith("_restore_stone"):
                if not active_edge(graphs[p,s,base_arm,64],targets):
                    src=base_arm+("_drop_spurious" if arm.endswith("_drop_spurious") else "")
                    assert outcome==controls[p,s,src,64,k]
                    audit["inactive_noop_rows"]+=1
        assert key not in frozen
        frozen[key]=outcomes(r)
    assert all(acquire[p,s,a]["worlds"]==64 for p,s,a in product(slots,streams,(N,E,G)))
    if w=="B":
        assert len(old_edits)==n*len(streams)*3
        check_edits(graphs,targets,drops,soft,f"enriched_{fit}",audit)
    expected={(F,0)} | set(product((N,E,G),cuts))
    if w=="B":
        expected.update((a,0 if a in (LA[0],POST[0],POST[1]) else 64) for a in POST+LA+QT)
    assert len(frozen)==n*len(slots)*len(streams)*len(expected)
    arrays={}
    for a,c in sorted(expected):
        values=np.array([[[frozen[p,s,a,c,k] for k in range(1,n+1)] for s in streams] for p in slots])
        flags=np.array([[active_edge(graphs[p,s,a,c],targets) for s in streams] for p in slots])
        arrays[a,c]=(values,flags)
    return arrays,acquire,local


def pct(samples):
    return np.quantile(samples,[.025,.975],axis=0,method="linear").T


def contrast(w, data, names):
    # dimensions: fit x slot x stream x map x statistic. Every subtraction is
    # made at the paired map before any averaging or resampling takes place.
    fits, slots, streams, n, _=panel(w)
    avg=data.mean(axis=(0,1,2,3))
    perfit=data.mean(axis=(1,2,3))
    answer={name:dict(delta=float(avg[i]),by_fit=perfit[:,i].tolist()) for i,name in enumerate(names)}
    if w=="B":
        index=np.array(list(product(range(len(fits)), repeat=len(fits))))
        ci=pct(perfit[index].mean(axis=1))
        for i,name in enumerate(names):
            answer[name]["fit_ci95"]=ci[i].tolist()
        return answer
    averaged=data.mean(axis=(0,1))
    assert averaged.shape==(len(streams),n,len(names))
    rng=np.random.default_rng(20261121)
    draws=np.zeros((100000,len(names)))
    # Match the original map-stratified bootstrap, preserving the map across
    # every pair of arms, proposal and fitted controller in a given stream.
    for stream in streams:
        for k in range(0,len(draws),1000):
            indices=rng.integers(n,size=(1000,n))
            draws[k:k+1000]+=averaged[stream,indices].mean(axis=1)/len(streams)
    ci_map=pct(draws)
    byslot=data.mean(axis=(0,2,3))
    rng=np.random.default_rng(20261121)
    draws.fill(0)
    for is_pro in (True,False):
        indices=[k for k,s in enumerate(slots) if s.startswith("pro_")==is_pro]
        weights=rng.integers(len(indices),size=(len(draws),len(indices)))
        draws+=byslot[indices][weights].sum(axis=1)/len(slots)
    ci_p=pct(draws)
    for j,name in enumerate(names):
        answer[name].update(map_ci95=ci_map[j].tolist(),proposal_ci95=ci_p[j].tolist(),
                            by_proposal=dict(zip(slots,byslot[:,j].tolist())))
    return answer


def summarize(w, grid, acq, local):
    fits,slots,streams,n,cuts=panel(w)
    result=dict(fits=fits,proposals=slots,streams=streams,maps_per_stream=n,
                unique_maps=n if w=="B" else n*len(streams),readout=(
                 "Up to 1024 native actions per rollout; 192 is the target window. "
                 "Metrics ending in 192 use the first 192 actions of that same rollout. "
                 "Requests count placement commands, requested counts episodes with >=1, "
                 "placement is the first-hit indicator including incidental hits."),
                analysis=("Paired on fit, proposal, stream and map. For each contrast subtract within pairs, "
                 "then average with equal weight. " +
                 ("Exact 4^4 fit-cluster resamples, retaining 4 streams and 64 common maps; "
                  "95% percentile intervals describe four fitted actors."
                  if w=="B" else "100000 paired map draws within stream and separate whole-proposal draws "
                  "within model, retaining observed fits. Seed 20261121; 95% percentile intervals.")),
                acquisition={},outcomes={},contrasts={})
    for a in (N,E,G):
        counts=Counter()
        for row in acq:
            if row["arm"]==a:
                counts.update({k:v for k,v in row.items() if k not in ("fit","arm","slot","stream")})
        result["acquisition"][a]=dict(counts)
    def stem(a,c):
        return a if c==0 else a+"_"+str(c)
    for (a,c),(values,flags) in grid.items():
        metrics={}
        for j,name in enumerate(COLS):
            val=values[...,j]
            metrics[name]=dict(mean=val.mean().item(),total=val.sum().item(),
                               totals_by_fit=val.sum(axis=(1,2,3)).tolist())
        result["outcomes"][stem(a,c)]=dict(episodes=values[...,0].size,metrics=metrics,
                        stone_to_placement_active=int(flags.sum()),graphs=flags.size,
                        effective_initialization="projected" if w!="B" or a=="soft_only" else "raw")
    cols=COLS if w=="B" else ("coverage","cow","coverage192")
    def diff(label,*terms):
        d=sum(x[0]*grid[x[1],x[2]][0] for x in terms)
        result["contrasts"][label]=contrast(w,d[..., [COLS.index(name) for name in cols]],cols)
    for c in cuts:
        for a,b in ((E,F),(E,N),(N,F),(G,F),(G,N),(G,E)):
            diff(stem(a,c)+" - "+stem(b,0 if b==F else c),(1,a,c),(-1,b,0 if b==F else c))
    if w!="B": return result
    result["initialization_note"]=("Archived I records label the parent as raw. The soft_only graph actually "
        "replaces all explicit soft-facilitator scores by 0.01; the reducer verifies the full graph state.")
    result["local_on_ordinary_states"]={}
    for arm in (F,N,E):
        cnt=Counter()
        for row in local:
            if arm==row["arm"]:
                cnt.update({k:v for k,v in row.items() if k not in ("fit","stream","arm")})
        for k in ("fallback","changed_distribution","changed_choice","placement_unfinished",
                  "placement_unavailable","placement_available","placement_mass_ordinary","placement_mass_one_step"):
            cnt[k]+=0
        assert cnt["placement_unfinished"]==cnt["placement_available"]+cnt["placement_unavailable"]
        result["local_on_ordinary_states"][arm]=dict(cnt,
           changed_distribution_fraction=cnt["changed_distribution"]/cnt["decisions"],
           changed_choice_fraction=cnt["changed_choice"]/cnt["decisions"],
           placement_unavailable_fraction=cnt["placement_unavailable"]/cnt["placement_unfinished"],
           placement_mean_mass_given_available={s:cnt["placement_mass_"+s]/cnt["placement_available"]
              if cnt["placement_available"] else None for s in ("ordinary","one_step")})
    for a in ("initial_plus_stone","soft_only"):
        diff(a+" - fixed",(1,a,0),(-1,F,0))
    for l,arm,c in zip(LA,(F,N,E),(0,64,64)):
        diff(l+" - "+stem(arm,c),(1,l,c),(-1,arm,c))
    for arm in (N,E):
        restore=arm+"_restore_stone"
        drop=arm+"_drop_spurious"
        group=arm+"_restore_incoming"
        both=arm+"_restore_incoming_drop_spurious"
        sched="one_step_"+arm
        for a,b in ((arm,restore),(drop,arm),(group,arm),(both,arm),(both,drop),(both,group)):
            diff(a+" - "+b,(1,a,64),(-1,b,64))
        for a in (restore,drop,group,both):
            diff(a+" - fixed",(1,a,64),(-1,F,0))
        diff(arm+" focal interaction",(1,arm,64),(-1,restore,64),(-1,"initial_plus_stone",0),(1,F,0))
        diff(arm+" block x false interaction",(1,both,64),(-1,group,64),(-1,drop,64),(1,arm,64))
        diff(sched+" - one_step_initial",(1,sched,64),(-1,LA[0],0))
        diff(arm+" scheduler interaction",(1,sched,64),(-1,LA[0],0),(-1,arm,64),(1,F,0))
    diff("one_step_ES_paired - one_step_N_paired",(1,LA[2],64),(-1,LA[1],64))
    return result


def writecsv(path, rows):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",newline="",encoding="utf8") as f:
        cols=list(dict.fromkeys(k for row in rows for k in row))
        dest=csv.DictWriter(f,fieldnames=cols,restval=0)
        dest.writeheader()
        dest.writerows(rows)
    tmp.replace(path)


def process(args,w):
    prefix="B" if w=="B" else "AE"
    src=args.evidence/f"Incremental_{prefix}_numerical_control_20261120.zip"
    units,acq,local=[],[],[]
    counts=Counter()
    fits,slots,streams,n,_=panel(w)
    drops={}
    if w=="B":
        for r in READ(args.edges)["records"]:
            if r["cut"]==64:
                key=r["actor"],r["stream"],r["arm"]
                assert key not in drops
                drops[key]=[tuple(x) for x in r["drop_edges"]]
        assert len(drops)==32
    with ZipFile(src) as z:
        soft=[]
        if w=="B":
            soft=[(r["from_achievement"],r["to_achievement"])
                  for r in json.loads(z.read("runtime/priors/pro_2.json"))["edge_priors"]
                  if r["edge_type"]=="soft_facilitator"]
            assert soft
        for fit in fits:
            result,cells,states=extract(z,args.records,w,fit,drops,soft,counts)
            print(w,fit,"paired input, graph, and common prefixes verified",flush=True)
            units.append(result)
            acq.extend(dict(fit=fit,slot=p,stream=s,arm=a,**c) for (p,s,a),c in cells.items())
            local.extend(dict(fit=fit,stream=s,arm=a,**c) for (s,a),c in states.items())
    grid={k:tuple(np.stack([u[k][i] for u in units]) for i in (0,1)) for k in units[0]}
    result=summarize(w,grid,acq,local)
    result.update(wave=w,verification=dict(counts),archive=src.name)
    # Published anchor checks are on archived controls, not constraints on new outcomes.
    out=result["outcomes"]
    if w=="B":
        assert [out[a]["metrics"]["placement"]["total"] for a in (F,N+"_64",E+"_64")]==[276,1,187]
        assert [out[a]["metrics"]["requests"]["total"] for a in (F,N+"_64")]==[446,2]
        assert [out[a]["stone_to_placement_active"] for a in (N+"_64",E+"_64")]==[16,7]
        assert counts["exact_replayed_control_rows"]==3072 and counts["inactive_noop_rows"]==9*64*3
    else:
        compare=result["contrasts"]["ES_paired_64 - fixed"]["coverage"]
        assert (round(compare["delta"],3),[round(x,3) for x in compare["map_ci95"]])==(
           (.026,[-.136,.187]) if w=="A" else (-.102,[-.298,.090])), compare
    args.out.mkdir(parents=True,exist_ok=True)
    writecsv(args.out/(w+"_acquisition.csv"),acq)
    if local: writecsv(args.out/(w+"_ordinary_states.csv"),local)
    cells=[]
    path=args.out/(w+"_episodes.csv.gz")
    tmp=path.with_suffix(".tmp")
    with gzip.open(tmp,"wt",compresslevel=4,encoding="utf8",newline="") as f:
        dest=csv.writer(f)
        dest.writerow(("arm","cut","fit","slot","stream","focal_active","effective_initialization","seed",*COLS))
        for (a,c),(values,flags) in grid.items():
            project="projected" if w!="B" or a=="soft_only" else "raw"
            for i,j,s in product(range(len(fits)),range(len(slots)),streams):
                base=(a,c,fits[i],slots[j],s,int(flags[i,j,s]),project)
                data=values[i,j,s]
                for k in range(n): dest.writerow((*base,seed0(w,s,False)+k,*data[k]))
                cells.append(dict(arm=a,cut=c,fit=fits[i],slot=slots[j],stream=s,focal_active=int(flags[i,j,s]),
                    effective_initialization=project,maps=n,**dict(zip(COLS,data.sum(axis=0).tolist()))))
    tmp.replace(path)
    writecsv(args.out/(w+"_cells.csv"),cells)
    path=args.out/(w+"_summary.json")
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(path)
    print(path, result["verification"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wave",action="append",choices=["A","E","B"])
    p.add_argument("--records",type=Path,default=RECORDS)
    p.add_argument("--edges",type=Path,default=HERE.parent/"edge_audit/intervention_edges.json")
    p.add_argument("--evidence",type=Path,default=EVIDENCE)
    p.add_argument("--out",type=Path,default=HERE/"analysis")
    args=p.parse_args()
    assert not sys.flags.optimize
    for w in dict.fromkeys(args.wave or ["B","A","E"]): process(args,w)
