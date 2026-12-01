"""Read-only linkage/accounting checks; writes a separate summary, not raw results."""
import argparse
import copy
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
from eval_selector22 import (
    ACQ, COW, EVAL, FITS, HERE, IDX, NODES, SWORD, TARGETS,
    GraphState, read, digest, new_graph, load_prior, probabilities, save, sha,
    uniform_sequence, HORIZON, WINDOW, DECISIONS, TargetProvider, choose, MEMORY,
)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def trace(a):
    return (a["reset_state_sha256"], a["primitive_uniform_sha256"], a["decision_uniform_sha256"],
            a["actions"], a["first_hit_steps"], a["decisions"], a["stop_reason"])


def verify_row(r):
    n, ds, hits = r["native_steps"], r["decisions"], r["first_hit_steps"]
    assert len(r["actions"]) == n <= HORIZON and len(ds) <= DECISIONS
    assert all(0<=x<17 for x in r["actions"])
    assert all(1<=e<=n for e in hits.values())
    assert r["coverage"] == len(hits)
    assert r["primitive_uniform_sha256"] == digest(uniform_sequence(r["seed"],r["stream"],1,HORIZON))
    assert r["decision_uniform_sha256"] == digest(uniform_sequence(r["seed"],r["stream"],0,DECISIONS))
    for i, d in enumerate(ds):
        start,end = d["start_step"],d["end_step"]
        assert start == (ds[i-1]["end_step"] if i else 0) and 0 < end-start <= WINDOW
        assert d["mask"] == {t: t in hits and hits[t]<=start for t in TARGETS}
        assert d["target_hit"] == (hits.get(d["target"]) == end)
    assert n == ds[-1]["end_step"]
    if r["phase"] != "acquisition":
        assert not r["paired_commits"] and not r["witnesses"] and not r["ES_pair_credits"]
        assert r["graph_start"] == r["graph_end"]
        assert all(not d["probe"] for d in ds)
        if r["phase"] == "direct_cow":
            assert len(ds)==1 and n<=WINDOW and ds[0]["target"]==COW
        return
    start, stop = r["graph_start"], r["graph_end"]
    p = probabilities(GraphState.from_json(start))
    a,b = (np.asarray(start[key]).copy().reshape(NODES,NODES) for key in ("alpha","beta"))
    commits = r["paired_commits"]
    credits = r["ES_pair_credits"]
    by_step = Counter()
    assert commits[-1]["trigger"] == "terminal" and commits[-1]["step"] == n
    for x,xs in hits.items():
        for y,ys in hits.items():
            if xs < ys:
                a[IDX[x],IDX[y]] += 1
                b[IDX[y],IDX[x]] += 1
                by_step[ys] += 2
    observed = 0
    before = 0
    for u in commits:
        step = u["step"]
        count = sum(x for k,x in by_step.items() if before<k<=step)
        assert count == u["observations"]
        observed += count
        before = step
    assert observed == sum(by_step.values())
    witnesses = {tuple(w["edge"]):w for w in r["witnesses"]}
    assert set(witnesses) == {(x,y) for x in TARGETS for y in hits if x not in hits and p[IDX[x],IDX[y]]>.5}
    for (x,y),w in witnesses.items():
        assert w["target_first_step"]==hits[y]
        assert w["beta_added"]==int(r["arm"].endswith("_witness"))
        idx = IDX[x],IDX[y]
        assert np.isclose(w["p_start"],p[idx]) and np.isclose(w["p_after_paired"],a[idx]/(a[idx]+b[idx]))
        b[idx] += w["beta_added"]
        assert np.isclose(w["p_final"],a[idx]/(a[idx]+b[idx]))
    for x,key in ((a,"alpha"),(b,"beta")):
        np.testing.assert_allclose(x.flatten(),stop[key],rtol=0,atol=1e-12)
    assert not any(stop[k][i] for k in ("pending_positive","pending_counter") for i in range(NODES**2))
    assert stop["first_hit_count"] == start["first_hit_count"]+len(hits)
    assert stop["update_count"] == start["update_count"]+len(commits)
    es_probes = [d["probe"] for d in ds if d["probe"]] if r["arm"].startswith("ES") else []
    assert len(es_probes) == len(credits) <= 3
    assert len({c["pair_key"] for c in es_probes}) == len({c["mask"] for c in es_probes}) == len(credits)
    for c,probe in zip(credits,es_probes):
        x,y = probe["pair"]
        assert c["pair_key"] == probe["pair_key"]
        assert c["discriminating"] == (x in hits and y in hits and hits[x]<hits[y])
        assert c["first_hit"] == (x in hits or y in hits)


def verify_schedule(row, prev_history, soft):
    """Check that each native command used the registered graph vintage/RNG draw."""
    g = GraphState.from_json(row["graph_start"])
    mutable = row["phase"] == "acquisition"
    mode = row["arm"].split("_")[0] if mutable else "N"
    p = TargetProvider(g, mutable=mutable)
    hits = row["first_hit_steps"]
    executed = row["decisions"]
    mask_before, pairs_before = set(), set()
    commits = iter(row["paired_commits"])
    pending = next(commits,None)
    begin = 0
    for k,d in enumerate(executed):
        while pending and pending["step"] <= d["start_step"]:
            stop = pending["step"]
            for x,xs in hits.items():
                for y,ys in hits.items():
                    if xs < ys and begin < ys <= stop:
                        g.alpha[IDX[x]*NODES+IDX[y]] += 1.
                        g.beta[IDX[y]*NODES+IDX[x]] += 1.
            begin = stop
            pending = next(commits,None)
        u = uniform_sequence(row["seed"],row["stream"],0,DECISIONS)[k]
        target, probe, candidates, distribution = choose(
            p, d["mask"], float(u), mode, prev_history, row["ordinal"], mask_before, pairs_before, soft)
        if row["phase"] == "direct_cow":
            target = COW
        assert target == d["target"] and u == d["target_uniform"]
        assert json.dumps(probe,sort_keys=True) == json.dumps(d["probe"],sort_keys=True)
        assert json.dumps(candidates,sort_keys=True) == json.dumps(d["candidates"],sort_keys=True)
        assert d["ordinary_support"] == [n for n,v in zip(TARGETS,distribution) if v>0]
    expected_history = copy.deepcopy(prev_history)
    for c in row["ES_pair_credits"]:
        current = expected_history.setdefault(c["pair_key"], {
            "pair":c["record_after"]["pair"], "attempts":0, "first_hit_yield":0, "discriminating_yield":0,
            "consecutive_zero_yield":0, "cooldown_until_world":0, "retired":False,
        })
        current["attempts"] += 1
        current["first_hit_yield"] += int(c["first_hit"])
        current["discriminating_yield"] += int(c["discriminating"])
        current["consecutive_zero_yield"] = 0 if c["discriminating"] else current["consecutive_zero_yield"]+1
        if current["consecutive_zero_yield"] >= MEMORY["zero_yield_attempts_before_cooldown"]:
            current["cooldown_until_world"] = row["ordinal"] + MEMORY["cooldown_worlds"]
            current["consecutive_zero_yield"] = 0
        if c["discriminating"] and c["crosses"] and row["ES_signature_movement"]["moved"]:
            current["retired"] = True
        assert current == c["record_after"]
    assert expected_history == row["ES_history"]
    return expected_history


def metrics(rr):
    steps = [r["first_hit_steps"] for r in rr]
    ds = [d for r in rr for d in r["decisions"]]
    selected = [d for d in ds if d["target"]==COW]
    return {
        "n":len(rr),"cow_hits":sum(COW in h for h in steps),"sword_hits":sum(SWORD in h for h in steps),
        "strict_cow_before_sword":sum(COW in h and SWORD in h and h[COW]<h[SWORD] for h in steps),
        "strict_sword_before_cow":sum(COW in h and SWORD in h and h[SWORD]<h[COW] for h in steps),
        "tied_cow_sword":sum(COW in h and SWORD in h and h[COW]==h[SWORD] for h in steps),
        "cow_without_sword":sum(COW in h and SWORD not in h for h in steps),
        "cow_ordinary_eligible_decisions":sum(COW in d["ordinary_support"] for d in ds),
        "cow_probe_offer_decisions":sum(any(c["probe_target"]==COW for c in d["candidates"]) for d in ds),
        "cow_selected":len(selected),"cow_request_hits":sum(d["target_hit"] for d in selected),
        "cow_request_reasons":dict(Counter(d["reason"] for d in selected)),
        "cow_worlds_selected":sum(any(d["target"]==COW for d in r["decisions"]) for r in rr),
        "cow_worlds_ordinary_eligible":sum(any(COW in d["ordinary_support"] for d in r["decisions"]) for r in rr),
        "cow_worlds_probe_offered":sum(any(any(c["probe_target"]==COW for c in d["candidates"]) for d in r["decisions"]) for r in rr),
        "focal_witness_eligible":sum(w["edge"]==[SWORD,COW] for r in rr for w in r["witnesses"]),
        "focal_witness_beta_added":sum(w["beta_added"] for r in rr for w in r["witnesses"] if w["edge"]==[SWORD,COW]),
        "witness_beta_added":sum(w["beta_added"] for r in rr for w in r["witnesses"]),
        "achievements_by_goal":{t:sum(t in h for h in steps) for t in TARGETS},
        "mean_distinct_achievements":mean(r["coverage"] for r in rr),
        "native_steps":sum(r["native_steps"] for r in rr),
        "stop_reasons":dict(Counter(r["stop_reason"] for r in rr)),
        "cow_hit_worlds":[r["seed"] for r in rr if COW in r["first_hit_steps"]],
    }


def audit(out):
    complete, protocol = (read(out/n) for n in ("completion.json","protocol.json"))
    assert all(sha(out/n)==v for n,v in complete["sha256"].items())
    A,B,F = (rows(out/n) for n in ("acquisition.jsonl","evaluation.jsonl","frozen_graphs.jsonl"))
    D = rows(out/"direct_cow.jsonl") if not protocol["expanded"] else []
    for r in A+B+D:
        verify_row(r)
        assert r["reset_state_sha256"]==complete["reset_fingerprints"][str(r["seed"])]
    q,soft = load_prior()
    init = new_graph(q)
    chains, zero_dose, deltas = [], [], []
    for fit in FITS:
        assert [r["seed"] for r in D if r["fit"]==fit]==([] if protocol["expanded"] else list(EVAL))
        for r in D:
            if r["fit"]==fit:
                verify_schedule(r,{},soft)
        for s in range(2):
            arm_rows = {}
            for arm in protocol["arms"]:
                ax,bx,fx = ([r for r in rr if (r["fit"],r["stream"],r["arm"])==(fit,s,arm)] for rr in (A,B,F))
                assert [r["seed"] for r in ax]==list(ACQ[s])
                assert [r["seed"] for r in bx]==list(EVAL)
                assert len(fx)==1 and ax[-1]["graph_end"]==fx[0]["graph"]
                prev, history = init.to_json(), {}
                for r in ax:
                    assert r["graph_start"]==prev
                    prev = r["graph_end"]
                    history = verify_schedule(r,history,soft)
                assert history == fx[0]["ES_history"]
                for r in bx:
                    assert r["graph_start"]==r["graph_end"]==fx[0]["graph"]
                    verify_schedule(r,{},soft)
                pp=probabilities(GraphState.from_json(prev))
                p0=probabilities(init)
                edge_changes = {f"{x}->{y}":float(pp[i,j]-p0[i,j]) for x,i in IDX.items() for y,j in IDX.items() if i!=j}
                m,n = metrics(ax), metrics(bx)
                chains.append({"fit":fit,"stream":s,"arm":arm,"acquisition":m,"frozen":n,
                            "final_p_sword_cow":float(pp[IDX[SWORD],IDX[COW]]),
                            "focal_crossed_in_acquisition":any(r["p_sword_cow"]<=.5 for r in ax),
                            "frozen_active_cow_blockers":ax[-1]["active_cow_blockers"],
                            "directed_edges_changed":sum(x!=0 for x in edge_changes.values()),
                            "all_462_edge_changes":edge_changes,
                            "ES_final_history":fx[0]["ES_history"]})
                arm_rows[arm] = (ax,bx,m,n)
            if protocol["expanded"]:
                na,nb,_,_ = arm_rows["N_paired"]
                wa,wb,wm,_ = arm_rows["N_witness"]
                equal_a = sum(trace(a)==trace(b) for a,b in zip(na,wa))
                equal_b = sum(trace(a)==trace(b) for a,b in zip(nb,wb))
                if wm["witness_beta_added"]==0:
                    assert equal_a==16 and equal_b==24 and na[-1]["graph_end"]==wa[-1]["graph_end"]
                zero_dose.append({"fit":fit,"stream":s,"extra_beta_events":wm["witness_beta_added"],
                                  "exact_acquisition_trace_matches":equal_a,"exact_frozen_trace_matches":equal_b})
            _,base,_,bm=arm_rows["N_paired"]
            for arm,(_, ar,_,am) in arm_rows.items():
                if arm=="N_paired":
                    continue
                pairs=[(COW in b["first_hit_steps"],COW in a["first_hit_steps"]) for b,a in zip(base,ar)]
                deltas.append({"fit":fit,"stream":s,"arm":arm,"reference":"N_paired",
                        "cow_hit_count_delta":am["cow_hits"]-bm["cow_hits"],
                        "matched_cow_only_baseline":sum(b and not a for b,a in pairs),
                        "matched_cow_only_arm":sum(a and not b for b,a in pairs),
                        "mean_coverage_delta":am["mean_distinct_achievements"]-bm["mean_distinct_achievements"]})
    target=out/"audit_summary.json"
    assert not target.exists()
    save(target,{"verified":True,"arms":protocol["arms"],"panel_counts":complete["row_counts"],
                "controller_dev_hits":protocol["dev_hits"],"native_steps":sum(r["native_steps"] for r in A+B+D),
                "distinct_frozen_maps":len(EVAL),"reused_heldouts_across_fits_streams_arms":True,
                "chains":chains,"within_fit_stream_contrasts":deltas,"ordinary_witness_coupling":zero_dose,
                "direct_cow_heldout":[dict(metrics([r for r in D if r["fit"]==fit]),fit=fit) for fit in FITS] if D else []})
    print(f"Audited {len(A)} acquisition, {len(B)} frozen, {len(D)} direct cow runs; {len(chains)} chains.")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=HERE/"selector22_formal")
    audit(p.parse_args().out)
