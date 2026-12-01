"""Standalone Python stdlib independent reconstruction of scores, exposure and paired endpoints."""
import argparse, collections as co, gzip, hashlib, json, math, statistics
from pathlib import Path
HERE=Path(__file__).resolve().parent
C,S,D,W,T,P,L,B="eat_cow","make_iron_sword","collect_diamond","collect_wood","place_table","make_wood_pickaxe","make_wood_sword","collect_drink"
EDGES=((S,C),(D,C),(W,T),(T,P),(T,L))
FITS=(41101001,41101002)
CASES=("intact","single","double","missing","combined")
def read(p):return json.loads(p.read_text(encoding="utf8"))
def sh(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def output(p,obj):
    if p.exists():assert read(p)==obj,"refuse different aggregate"
    else:
        with p.open("x",encoding="utf8") as f:json.dump(obj,f,indent=2,allow_nan=False)
def analyze(folder,kind):
    history={}; origins={};resets={};uniforms={}; groups={}; maps={}; costs={};checkpoints={};graph={};ledgers={}
    if kind in ("types","mean"):parts=("mean","individual","fresh") if kind=="types" else ("mean",)
    elif kind=="closed":parts=("closed",)
    else:parts=("complex","complex_witness")
    edges=EDGES+(("collect_stone","place_stone"),) if kind=="closed" else EDGES
    for part in parts:
        for fit in FITS:
            base=folder/f"{part}_{fit}"
            start,done=map(read,(base/"start.json",base/"complete.json"))
            N=start["target_order"];ix={n:i for i,n in enumerate(N)}
            assert len(N)==len(ix)==22
            def idx(a,b):return 22*ix[a]+ix[b]
            def vals(gr):
                return [a/(a+b) for a,b in zip(gr["alpha"],gr["beta"])]
            assert checkpoints.setdefault(fit,start["checkpoint"])==start["checkpoint"]
            file=base/"trajectories.jsonl.gz";assert sh(file)==done["trajectory_sha256"]
            counts=co.Counter()
            for p in base.glob("*projection.json"):
                a=read(p);assert len(a)==462
                ledgers[p.name]={"active_raw":sum(u["raw"]>.5 for u in a.values()),"active_projected":sum(u["projected"]>.5 for u in a.values()),
                   "changed_active_edges":[k for k,u in a.items() if (u["raw"]>.5)!=(u["projected"]>.5)],
                   "focal":a[S+"->"+C],"changed_scores":sum(u["raw"]!=u["projected"] for u in a.values())}
            with gzip.open(file,"rt",encoding="utf8") as f:
                for line in f:
                    r=json.loads(line);ph=r["phase"];arm=r["arm"];s=r["stream"];cond=r["condition"];seed=r["seed"];ordinal=r["ordinal"]
                    key=(part,fit,s,cond,arm,ph);ck=(part,fit,s,cond,arm)
                    init=r["graph_start"];end=r["graph_end"]
                    code=r["actions"];n=len(code);hits=r["first_hit_steps"];ds=r["decisions"];pre=vals(init);post=vals(end)
                    assert n==r["native_steps"]<=1024 and 1<=len(ds)<=24 and all(0<=v<17 for v in code)
                    assert all(1<=u<=n for u in hits.values()) and len(hits)==r["coverage"]
                    assert resets.setdefault(seed,r["reset_state_sha256"])==r["reset_state_sha256"]
                    pair=(r["primitive_uniform_sha256"],r["decision_uniform_sha256"]);assert uniforms.setdefault((seed,s),pair)==pair
                    g=groups.setdefault(key,co.Counter());g["worlds"]+=1;g["actions"]+=n;g["coverage_sum"]+=len(hits)
                    for name in N:g[name]+=name in hits
                    g["cow_without_both"]+=C in hits and S not in hits and D not in hits
                    g["wood_strictly_before_table"]+=W in hits and T in hits and hits[W]<hits[T]
                    g["targeted_cow_hits"]+=sum(d["target"]==C and d["target_hit"] for d in ds)
                    g["cow_hit_no_command"]+=C in hits and all(d["target"]!=C for d in ds)
                    for a,b in edges:
                        k=a+"->"+b
                        g["forward:"+k]+=a in hits and b in hits and hits[a]<hits[b]
                        g["reverse:"+k]+=a in hits and b in hits and hits[b]<hits[a]
                        g["target_only:"+k]+=b in hits and a not in hits
                        g["witness_added:"+k]+=sum(z["beta_added"] for z in r["witnesses"] if z["edge"]==[a,b])
                        offdiag=idx(a,b)
                        if kind in ("closed","complex") and ph=="acquisition":
                            if pre[offdiag]>.5>=post[offdiag] and ("first_deactivation_ordinal:"+k) not in g:g["first_deactivation_ordinal:"+k]=ordinal
                            if pre[offdiag]<=.5<post[offdiag] and ("first_activation_ordinal:"+k) not in g:g["first_activation_ordinal:"+k]=ordinal
                    last=0
                    for d in ds:
                        step=d["start_step"];assert step==last and 0<d["end_step"]-step<=192
                        assert d["mask"]=={u:u in hits and hits[u]<=step for u in N}
                        last=d["end_step"];g["decisions"]+=1;g["cow_requested"]+=d["target"]==C
                        g["cow_in_ordinary_support"]+=C in d["ordinary_support"]
                        g["table_exposed_without_wood"]+=not d["mask"][W] and T in d["ordinary_support"]
                        g["table_selected_without_wood"]+=not d["mask"][W] and d["target"]==T
                        eligible=any(v["probe_target"]==C for v in d["candidates"]);probe=d["probe"]
                        g["cow_candidate"]+=eligible;g["cow_probe"]+=bool(probe and probe["probe_target"]==C)
                        if kind=="complex" and not d["mask"][C]:
                            # Both hypothesized sources are raw mechanics impossibilities for this
                            # action as mandatory prerequisites, not assumed absent by the selector.
                            until=max((u["step"] for u in r["paired_commits"] if u["step"]<=step),default=0)
                            def live_active(a):
                                j=idx(a,C);al,be=init["alpha"][j],init["beta"][j]
                                if a in hits and C in hits and max(hits[a],hits[C])<=until:
                                    al+=hits[a]<hits[C];be+=hits[C]<hits[a]
                                return not d["mask"][a] and al>be
                            if live_active(S) and live_active(D):
                                g["decisions_both_disputed_unmet"]+=1
                                g["cow_candidate_while_both_unmet"]+=eligible
                                assert not eligible
                    assert last==n
                    if ph=="acquisition":
                        if ordinal>1:assert history[ck]==init
                        elif ck in history:raise ValueError("duplicate chain")
                        elif kind=="complex":
                            scaffold={(W,T):.8,(T,P):.8,(T,L):.8}
                            if cond in ("missing","combined"):del scaffold[W,T]
                            if cond in ("single","double","combined"):scaffold[S,C]=.6
                            if cond in ("double","combined"):scaffold[D,C]=.6
                            assert all(math.isclose(pre[idx(a,b)],scaffold.get((a,b),.01),abs_tol=1e-14) for a in N for b in N)
                        history[ck]=end
                        al=init["alpha"].copy();be=init["beta"].copy()
                        for a in hits:
                            for b in hits:
                                if hits[a]<hits[b]:al[idx(a,b)]+=1;be[idx(b,a)]+=1
                        witness={(a,b) for a in N for b in hits if a not in hits and pre[idx(a,b)]>.5}
                        got={tuple(v["edge"]) for v in r["witnesses"]}
                        assert got==witness
                        for u in r["witnesses"]:
                            assert u["beta_added"]==int(arm.endswith("_witness"))
                            be[idx(*u["edge"])]+=u["beta_added"]
                        assert al==end["alpha"] and be==end["beta"]
                    else:
                        assert init==end and not r["paired_commits"] and not r["witnesses"] and all(not d["probe"] for d in ds)
                        if ck in history:assert history[ck]==init
                        if part=="mean" and cond=="projected_paired":
                            assert history[("mean",fit,s,cond,"N_paired")]==init
                        if part in ("individual","fresh"):
                            cache_key=(part,fit,cond,arm,"immutable_origin")
                            if cache_key not in origins:
                                ledger=read(base/(cond+"_projection.json"))
                                which="projected" if arm=="projected_fixed" else "raw"
                                origins[cache_key]=[ledger[a+"->"+b][which] if a!=b else .01 for a in N for b in N]
                            assert all(math.isclose(x,y,abs_tol=1e-14) for x,y in zip(origins[cache_key],pre))
                    if kind in ("types","mean"):expect=(41103000+100*s+ordinal-1 if ph=="acquisition" else 41304000+ordinal-1)
                    elif kind=="closed":expect=(41320000+ordinal-1 if ph=="acquisition" else 41304000+ordinal-1)
                    else:expect=(41310000+100*s+ordinal-1 if ph=="acquisition" else 41314000+ordinal-1)
                    assert seed==expect
                    graph[key]={a+"->"+b:post[idx(a,b)] for a,b in edges}
                    graph[key]["active_edges"]=sum(post[idx(a,b)]>.5 for a in N for b in N if a!=b)
                    graph[key]["active_into_cow"]=[a for a in N if a!=C and post[idx(a,C)]>.5]
                    origin=origins.setdefault(ck,pre)
                    if part=="mean":
                        ledger=ledger_mean if "ledger_mean" in locals() else None
                        if ledger is None:ledger_mean=read(base/"projection.json");ledger=ledger_mean
                        source="projected" if cond.startswith("projected") else "raw"
                        origin=[ledger[a+"->"+b][source] if a!=b else .01 for a in N for b in N]
                    graph[key]["changed_probability_offdiag"]=sum(abs(origin[idx(a,b)]-post[idx(a,b)])>1e-12 for a in N for b in N if a!=b)
                    graph[key]["activated_offdiag"]=sum(origin[idx(a,b)]<=.5<post[idx(a,b)] for a in N for b in N if a!=b)
                    graph[key]["deactivated_offdiag"]=sum(origin[idx(a,b)]>.5>=post[idx(a,b)] for a in N for b in N if a!=b)
                    if ph=="frozen":
                        m=maps.setdefault(key,{})
                        assert seed not in m
                        m[seed]=(C in hits,T in hits,len(hits),hashlib.sha256(bytes(code)).hexdigest())
                    counts["episodes"]+=1;counts["actions"]+=n
            assert counts=={"episodes":done["episodes"],"actions":done["native_actions"]}
            costs[f"{part}_{fit}"]={**dict(counts),"seconds":done["seconds"],"trajectory_sha256":done["trajectory_sha256"]}
    def sk(k):return "|".join(map(str,k))
    comparisons={}
    for key,y in maps.items():
        part,fit,s,cond,arm,ph=key
        if kind in ("types","mean"):
            ctrl=(part,fit,s,"raw_fixed","raw_fixed",ph) if part=="mean" else (part,fit,s,cond,"raw_fixed",ph)
        else:ctrl=("complex" if kind=="complex" else "closed",fit,s,cond,"N_paired",ph)
        x=maps[ctrl];assert set(x)==set(y) and len(x)==24
        comparisons[sk(key)]={m:dict(gains=sum(y[i][j]>x[i][j] for i in x),ties=sum(y[i][j]==x[i][j] for i in x),losses=sum(y[i][j]<x[i][j] for i in x)) for j,m in enumerate(("cow","table","coverage"))}
        comparisons[sk(key)]["identical_primitive_trace"]=sum(y[i][3]==x[i][3] for i in x)
    expected={"types":1408,"mean":544,"closed":960,"complex":3360}[kind]
    assert sum(z["episodes"] for z in costs.values())==expected
    return {"validated":True,"episodes":expected,"actions":sum(z["actions"] for z in costs.values()),
            "distinct_map_resets":len(resets),"separate_uniform_banks":len(uniforms),"cost":costs,"target_order":N,"projections":ledgers,
            "panel":{"|".join(map(str,k)):{"measures":dict(v),"last_graph":graph[k]} for k,v in groups.items()},
            "paired_vs_raw_fixed_or_N_paired":comparisons}
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("kind",choices=("types","mean","complex","closed"));arg=a.parse_args()
    y=HERE.parent/"complex_structures" if arg.kind=="complex" else HERE
    res=analyze(y,arg.kind);output(y/(arg.kind+"_independent.json"),res);print({k:res[k] for k in ("validated","episodes","actions","distinct_map_resets")})
