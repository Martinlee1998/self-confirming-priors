"""Check panel X against S/I and decompose coverage by controller and target.

Usage: python -B reduce_x.py --native Native22_records.zip --x Lookahead_records.zip --out analysis.json
Unpacked native22/ and lookahead/ folders also work. For folders pass --edges intervention_edges.json.
"""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from functools import lru_cache
import gzip
from itertools import product
import json
import math
from pathlib import Path
from zipfile import ZipFile

FITS=range(42110001,42110005)
ARMS=("N_paired","ES_paired")
PLACE="place_stone"
REAL={(t,PLACE) for t in ("collect_wood","place_table","make_wood_pickaxe","collect_stone")}
SUFFIX="_drop_spurious"
LINKS=("reset_rgb_sha256","reset_state_sha256","primitive_uniform_sha256","decision_uniform_sha256")
MAPS=set(product(range(4),range(42140000,42140064)))


class Reader:
    def __init__(self,path,folder):
        self.path=path
        self.folder=folder
        self.zip=ZipFile(path) if path.is_file() else None
    def data(self,p):
        name=f"{self.folder}/{p}"
        return self.zip.read(name) if self.zip else (self.path/p).read_bytes()
    def read(self,p):
        return json.loads(self.data(p))
    def rows(self,d,prefix):
        key=f"{self.folder}/{d}/{prefix}_"
        if self.zip:
            names=[n[len(self.folder)+1:] for n in self.zip.namelist() if n.startswith(key) and n.endswith(".jsonl.gz")]
        else:
            names=[f"{d}/{p.name}" for p in (self.path/d).glob(prefix+"_*.jsonl.gz")]
        assert sorted(names)==[f"{d}/{prefix}_{i:04d}.jsonl.gz" for i in range(len(names))]
        for p in sorted(names):
            for line in gzip.decompress(self.data(p)).splitlines():
                yield json.loads(line)


def parents(g,ts):
    return {t:{x for i,x in enumerate(ts) if i!=j and g["alpha"][22*i+j]>g["beta"][22*i+j]}
            for j,t in enumerate(ts)}


def edited_graphs(records,native,fit,ts):
    snapshots=native.read(f"I_{fit}/intervention_graphs.json")
    graphs={(r["stream"],r["arm"]):r["graph"] for r in snapshots}
    n={}
    for r in records:
        if r["actor"]!=f"enriched_{fit}" or r["cut"]!=64: continue
        s,k=r["stream"],r["arm"]
        assert (s,k) not in n
        orig=graphs[s,"initial"]
        new=deepcopy(graphs[s,k])
        edges=set(map(tuple,r["drop_edges"]))
        assert len(edges)==len(r["drop_edges"]) and edges.isdisjoint(REAL)
        before,raw=parents(new,ts),parents(orig,ts)
        for x,y in edges:
            assert x in before[y] and x not in raw[y]
            i=ts.index(x)*22+ts.index(y)
            for key in ("alpha","beta"): new[key][i]=orig[key][i]
        assert new==graphs[s,k+SUFFIX]
        assert parents(new,ts)[PLACE]==before[PLACE]
        n[s,k]=len(edges)
    assert set(n)==set(product(range(4),ARMS))
    return graphs,n


def event(r,ts,active,one_step,reference):
    hit,ds=r["first_hit_steps"],r["decisions"]
    assert set(hit)<=set(ts) and len(hit)==r["coverage"]
    assert len(r["actions"])==r["native_steps"]<=1024 and 1<=len(ds)<=24
    assert all(0<t<=r["native_steps"] for t in hit.values())
    assert r["phase"]=="evaluation" and r["ordinal"]==r["seed"]-42140000+1
    # Identical requested prefixes must yield identical actions and hit times.
    identity=tuple(r[k] for k in LINKS)
    assert reference.setdefault("pair",identity)==identity
    u=reference.setdefault("uniforms",{})
    node=reference.setdefault("prefix",{})
    end=0
    for j,d in enumerate(ds):
        t=d["target"]
        start=d["start_step"]
        assert end==start and not d["probe"] and not d["candidates"]
        end=d["end_step"]
        assert 0<end-start<=192
        assert d["target_hit"]==(start<hit.get(t,1025)<=end)
        assert d["mask"]=={x:hit.get(x,1025)<=start for x in ts}
        assert u.setdefault(j,d["target_uniform"])==d["target_uniform"]
        left={x for x in ts if not d["mask"][x]}
        avail=[x for x in ts if x in left and active[x].isdisjoint(left)]
        assert avail and avail==d["ordinary_support"]
        if one_step:
            scores={x:sum(1 for y in left if y not in avail and active[y].isdisjoint(left-{x})) for x in avail}
            avail=[x for x in avail if scores[x]==max(scores.values())]
            assert not d["fallback"] and scores==d["new_unlocks"] and avail==d["eligible_max"]
        cumulative=0.
        for selected in avail:
            cumulative+=1/len(avail)
            if d["target_uniform"]<cumulative: break
        assert selected==t
        values=(bytes(r["actions"][start:end]),d["reason"],d["target_hit"],
                {x:b for x,b in hit.items() if start<b<=end})
        expected,node=node.setdefault(t,(values,{}))
        assert values==expected
    assert end==r["native_steps"]
    obs=Counter({"coverage":len(hit),"coverage192":sum(t<=192 for t in hit.values()),
                 "placement_requests":sum(d["target"]==PLACE for d in ds),
                 "placement_on_request":sum(d["target"]==PLACE and d["target_hit"] for d in ds)})
    obs.update(hit.keys())
    obs["placement_incidental"]=obs[PLACE]-obs["placement_on_request"]
    assert obs["placement_incidental"]>=0
    for t in ("collect_sapling","place_plant",PLACE):
        obs["first:"+t]=int(ds[0]["target"]==t)
        obs["requests:"+t]=sum(d["target"]==t for d in ds)
    return obs


def paired_fit(native,x,records,fit):
    by=defaultdict(dict)
    paired=defaultdict(dict)
    x_pairs=defaultdict(dict)
    maxima=defaultdict(Counter)
    ci=native.read(f"I_{fit}/contract.json")
    ts=ci["target_order"]
    assert len(ts)==22
    graphs,drops=edited_graphs(records,native,fit,ts)
    active={k:parents(g,ts) for k,g in graphs.items()}
    for panel,reader,prefix in (("I",native,"edit"),("S",native,"schedule"),("X",x,"lookahead")):
        folder=f"{panel}_{fit}"
        c=reader.read(folder+"/contract.json")
        done=reader.read(folder+"/complete.json")
        replay=reader.read(folder+"/replay.json")
        assert replay["exact"] and c["checkpoint_sha256"]==ci["checkpoint_sha256"]
        assert c["fit"]==fit and c["target_order"]==ts
        assert (c["width"],c["native_steps"],c["target_window"],c["decision_limit"])==(32,1024,192,24)
        if panel=="X":
            assert replay["source"]=="S" and replay["arms"]==list(ARMS)
            assert (replay["stream"],replay["ordinal"],replay["rows"])==(0,1,2)
            assert done["evaluation"]==512 and not c["training_updates"] and not c["provider_calls"]
        count=Counter()
        for r in reader.rows(folder,prefix):
            count["evaluation"]+=1
            count["actions"]+=r["native_steps"]
            if panel=="I" and r["arm"] not in ("initial",*ARMS,*(k+SUFFIX for k in ARMS)): continue
            k=r["arm"].removeprefix("one_step_") if panel!="I" else r["arm"]
            if panel=="X":
                assert r["intervention"]=="drop_spurious" and k==r["source_arm"]+SUFFIX
            if panel=="S": assert k==r["source_arm"]
            s,key=r["stream"],(r["stream"],r["seed"])
            assert key in MAPS and r["fit"]==fit and r["proposal"]=="pro_2"
            assert r["cut"]==(0 if k=="initial" else 64)
            assert r["graph_start"]==r["graph_end"]==graphs[s,k]
            arm=("I:" if panel=="I" else "S:")+k
            assert key not in by[arm]
            if panel!="I":
                maxima[arm]["|".join(r["decisions"][0]["eligible_max"])]+=1
            if panel=="X":
                x_pairs[key][r["source_arm"]]=r
            by[arm][key]=event(r,ts,active[s,k],panel!="I",paired[key])
        assert all(done[k]==count[k] for k in ("evaluation","actions"))
    assert len(by)==10 and all(set(rows)==MAPS for rows in by.values())
    totals={k:sum_obs(v.values()) for k,v in by.items()}
    # With no active-set change the scheduler's input is unchanged.
    for (stream,arm),ndrop in drops.items():
        if ndrop==0:
            for method in ("I:","S:"):
                assert all(row==by[method+arm+SUFFIX][key] for key,row in by[method+arm].items() if key[0]==stream)
    diag=Counter()
    for key,pair in x_pairs.items():
        n,m=[pair[a] for a in ARMS]
        diag["pairs"]+=1
        diag["different_graph_scores"]+=n["graph_start"]!=m["graph_start"]
        diag["different_active_graphs"]+=active[key[0],ARMS[0]+SUFFIX]!=active[key[0],ARMS[1]+SUFFIX]
        diag["different_actions"]+=n["actions"]!=m["actions"]
        diag["different_hit_times"]+=n["first_hit_steps"]!=m["first_hit_steps"]
        for field in ("eligible_max","target","ordinary_support"):
            diag["different_"+field]+=([d[field] for d in n["decisions"]]!=[d[field] for d in m["decisions"]])
        for u,v in zip(n["decisions"],m["decisions"]):
            if u["ordinary_support"]!=v["ordinary_support"]:
                diag["different_support_decisions"]+=1
                diag["only_placement_added_with_zero_gain"]+=(
                        PLACE not in u["ordinary_support"]
                        and [x for x in v["ordinary_support"] if x!=PLACE]==u["ordinary_support"]
                        and v["new_unlocks"]=={**u["new_unlocks"],PLACE:0}
                        and max(v["new_unlocks"].values())>0)
    return ts,totals,{k:[drops[s,k] for s in range(4)] for k in ARMS},diag,maxima


def sum_obs(rows):
    total=Counter()
    for row in rows: total.update(row)
    return total


@lru_cache(None)
def estimate(values):
    draws=sorted(sum(xs)/4 for xs in product(values,repeat=4))
    def q(p):
        a=p*255
        return draws[int(a)]+(draws[math.ceil(a)]-draws[int(a)])*(a-int(a))
    return dict(net=sum(values)*256,per_episode=sum(values)/4,ci95=[q(.025),q(.975)],by_fit=values)


def summarize(answers):
    ts=answers[0][0]
    assert all(t==ts for t,*_ in answers)
    def diff(*expr):
        names=["coverage","coverage192","placement_requests","placement_on_request","placement_incidental",
               *ts,*("first:"+x for x in ("collect_sapling","place_plant",PLACE)),
               *("requests:"+x for x in ("collect_sapling","place_plant",PLACE))]
        result={name:estimate(tuple(sum(sign*totals[key][name] for sign,key in expr)/256
                                    for _,totals,*_ in answers)) for name in names}
        assert result["coverage"]["net"]==sum(result[t]["net"] for t in ts)
        return result
    arms={k:diff((1,k)) for k in answers[0][1]}
    contrasts={}
    for k in ARMS:
        s,i="S:"+k,"I:"+k
        x,j=s+SUFFIX,i+SUFFIX
        contrasts[k]=dict(one_step_over_initial=diff((1,s),(-1,"S:initial")),
                          one_step_edited_over_initial=diff((1,x),(-1,"S:initial")),
                          keep_false_one_step=diff((1,s),(-1,x)),
                          keep_false_ordinary=diff((1,i),(-1,j)),
                          interaction=diff((1,s),(-1,x),(-1,i),(1,j)),
                          schedule_full=diff((1,s),(-1,i)),
                          schedule_edited=diff((1,x),(-1,j)))
    return dict(fits=list(FITS),maps_per_stream=64,streams=4,episodes_per_arm=1024,
        interval="All 256 ordered resamples of four whole fits; linear percentiles. Same 64 maps in every stream.",
        metric="net: summed counts or signed count changes across 1024 episodes. Coverage: distinct first hits through episode end. S: one-step, I: ordinary. Effects of retaining false additions are full minus edited.",
        drop_counts_by_fit_stream={str(fit):v[2] for fit,v in zip(FITS,answers,strict=True)},
        edited_pair_check=sum_obs(v[3] for v in answers),
        first_one_step_maxima={k:sum_obs(v[4][k] for v in answers) for k in answers[0][4]},
        arms=arms,schedule_initial=diff((1,"S:initial"),(-1,"I:initial")),contrasts=contrasts)


def main():
    if not __debug__: raise RuntimeError("Run without -O")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native",type=Path,required=True)
    p.add_argument("--x",type=Path,required=True)
    p.add_argument("--edges",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    native,x=Reader(a.native,"native22"),Reader(a.x,"lookahead")
    if not native.zip and not a.edges: p.error("Need --edges for an unpacked native22 directory")
    records=json.loads(a.edges.read_bytes() if a.edges else native.zip.read("edge_audit/intervention_edges.json"))["records"]
    result=summarize([paired_fit(native,x,records,fit) for fit in FITS])
    with a.out.open("x",encoding="utf8") as f: json.dump(result,f,indent=2)
    for arm,comparisons in result["contrasts"].items():
        for key,d in comparisons.items():
            v=d["coverage"]
            print(arm,key,round(v["per_episode"],4),[round(z,4) for z in v["ci95"]],
                  [int(d[t]["net"]) for t in ("coverage","collect_sapling","place_plant",PLACE)])


if __name__=="__main__": main()
