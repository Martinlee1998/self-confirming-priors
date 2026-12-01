"""Fixed native22 neural acquisition/freeze panel; no teacher at evaluation."""
import argparse
import ast
import copy
import hashlib
import json
import math
import os
import time
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from neural22 import BASE, HERE, PUBLIC, PublicCapture, TARGETS, crafter, make_model, policy_forward, save

FORMAL_SRC = BASE / "experiments/alpagd_rl/formal_20260810"
GRAPH_SRC = FORMAL_SRC / "pc3_v11_graph_recovery/run_graph_recovery.py"
FRONTIER_SRC = FORMAL_SRC / "pc3_v13_evidence_seeking/run_evidence_seeking.py"
PRIOR_PATHS = [PUBLIC / f"results/alpagd_g7_prompt_schema_repair_capture_v1/parsed_outputs/repair_prior_{n}.json"
               for n in (1, 2, 3)]
FITS = (41101001, 41101002)
TRAIN = tuple(range(41100000, 41100512))
DEV = tuple(range(41102000, 41102032))
ACQ = tuple(tuple(41103000 + 100*s + k for k in range(16)) for s in range(2))
EVAL = tuple(range(41104000, 41104024))
SMOKE = tuple(range(41099000, 41099004))
NODES = len(TARGETS)
IDX = {n: i for i, n in enumerate(TARGETS)}
COW, SWORD = "eat_cow", "make_iron_sword"
HORIZON, WINDOW, DECISIONS = 1024, 192, 24
MINIMUM = ("N_paired", "ES_paired")
EXPANDED = MINIMUM + ("type_paired", "type_witness", "N_witness")
ACTOR_FIELDS = {"pixels", "hud16", "achieved22", "prev_action",
                "prev_observable_achievement_delta", "ego_delta", "facing",
                "episode_boundary", "target_onehot22", "normalized_target_age"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(value.tobytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def bind_source(path, names, namespace):
    definitions = [n for n in ast.parse(path.read_text()).body
                   if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert {n.name for n in definitions} == set(names)
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), namespace)


_g = dict(globals(), ARMS=("O", "F", "U", "D"), V11Error=ValueError)
bind_source(GRAPH_SRC, {"_edge_index", "GraphState", "TargetProvider"}, _g)
GraphState, TargetProvider = _g["GraphState"], _g["TargetProvider"]
PROTOCOL = read(FRONTIER_SRC.with_name("protocol.json"))
MEMORY = PROTOCOL["pair_memory"]
_es = dict(globals(), v11=types.SimpleNamespace(**_g))
bind_source(FRONTIER_SRC, {"_mask_key", "_pair_key", "_history_record", "_frontier_candidates"}, _es)
frontier_candidates, history_record = _es["_frontier_candidates"], _es["_history_record"]


def load_prior():
    proposals, types = [], []
    for path in PRIOR_PATHS:
        entries = read(path)["edge_priors"]
        p, soft = {}, set()
        for e in entries:
            a, b, v = e["from_achievement"], e["to_achievement"], e["prior_probability"]
            assert a != b and a in IDX and b in IDX and (a,b) not in p and 0 <= v <= 1
            p[a,b] = v
            if e["edge_type"] == "soft_facilitator":
                soft.add((a,b))
        proposals.append(p)
        types.append(soft)
    q = {(a,b): sum(p.get((a,b), .01) for p in proposals)/3
         for a in TARGETS for b in TARGETS if a != b}
    assert len(q) == 462 and math.isclose(q[SWORD,COW], .60)
    assert (SWORD,COW) in set.intersection(*types)
    return q, set.intersection(*types)


def new_graph(q):
    p = [q.get((a,b), .01) for a in TARGETS for b in TARGETS]
    return GraphState("U", [10*x for x in p], [10*(1-x) for x in p],
                      [0.] * NODES**2, [0.] * NODES**2)


def probabilities(g):
    a, b = (np.asarray(v).reshape(NODES,NODES) for v in (g.alpha, g.beta))
    return a/(a+b)


def uniform_sequence(seed, stream, kind, n):
    return np.random.default_rng(np.random.SeedSequence([seed, stream, kind, 41101999])).random(n)


def inverse_cdf(probs, uniforms):
    assert np.isfinite(probs).all() and np.allclose(probs.sum(-1), 1.0, atol=1e-6)
    return np.minimum((np.cumsum(probs, axis=-1) <= np.asarray(uniforms)[..., None]).sum(-1), 16)


class StableEnv(crafter.Env):
    """Isolated reproduction of the previous process-local enumeration fix."""
    stable_reorders = 0

    def _balance_object(self, chunk, objs, cls, *args, **kwargs):
        objs = list(objs)
        ids = [int(self._world._obj_map[tuple(obj.pos)]) for obj in objs]
        ordered = sorted(zip(ids, objs), key=lambda pair: pair[0])
        assert all(i > 0 for i, _ in ordered)
        self.stable_reorders += int(ids != [i for i, _ in ordered])
        return super()._balance_object(chunk, [obj for _, obj in ordered], cls, *args, **kwargs)


def reset_fingerprint(env, obs):
    # Auditor only: data never returned by actor_input or read by the selector.
    d = hashlib.sha256(obs.tobytes())
    world = env._world
    for arr in (world._mat_map, world._obj_map):
        d.update(arr.tobytes())
    d.update("|".join(type(o).__name__ for o in world._objects).encode())
    name, values, pos, has_gauss, cached = world.random.get_state()
    d.update(values.tobytes())
    d.update(repr((name, pos, has_gauss, cached)).encode())
    return d.hexdigest()


def choose(provider, mask, uniform, mode, hist, ordinal, used_masks, used_pairs, soft):
    distribution = provider.distribution(mask, 0)
    candidates = []
    if mode == "ES":
        candidates = frontier_candidates(provider, mask, hist, ordinal, used_masks, used_pairs)
        if candidates:
            high = max(c["decision_impact"] for c in candidates)
            ties = sorted([c for c in candidates if math.isclose(c["decision_impact"], high, abs_tol=1e-12)],
                          key=lambda c: c["pair_key"])
            c = ties[int(uniform*len(ties))]
            used_masks.add(c["mask"])
            used_pairs.add(c["pair_key"])
            return c["probe_target"], c, candidates, distribution
    elif mode == "type" and len(used_pairs) < 2:
        for b in sorted(TARGETS):
            if mask[b] or b in used_pairs:
                continue
            blockers = [a for a in TARGETS if a != b and not mask[a] and
                        provider.graph.probability(IDX[a], IDX[b]) > .5]
            if blockers and all((a,b) in soft for a in blockers):
                candidates.append({"probe_target": b, "blockers": blockers, "rule": "unanimous_soft"})
        if candidates:
            c = candidates[int(uniform*len(candidates))]
            used_pairs.add(c["probe_target"])
            return c["probe_target"], c, candidates, distribution
    return provider.select(mask, 0, uniform), None, candidates, distribution


def blocker_mask(p):
    active = p > .5
    np.fill_diagonal(active, False)
    return active


def acyclic(active):
    survivors = active.copy()
    for _ in range(NODES):
        roots = ~survivors.any(axis=0)
        if not survivors.any():
            return True
        if not (survivors[roots].any()):
            return False
        survivors[roots] = False
    return not survivors.any()


def signature_movement(before, after):
    """Exact support equality over all nonempty unfinished subsets, with early witness."""
    p, q = probabilities(before), probabilities(after)
    pa, qa = blocker_mask(p), blocker_mask(q)
    same = np.array_equal(pa, qa)
    if np.array_equal(p,q) or (same and acyclic(pa)):
        return {"moved": False, "proof": "identical_probabilities_or_active_DAG"}
    a, b = TargetProvider(before, mutable=False), TargetProvider(after, mutable=False)
    support = lambda v: [n for n, x in zip(TARGETS,v) if x > 0]
    candidate_masks = [set(TARGETS)]
    candidate_masks.extend({TARGETS[i], TARGETS[j]} for i in range(NODES) for j in range(i+1,NODES)
                           if pa[i,j] != qa[i,j] or pa[j,i] != qa[j,i])
    for unfinished in candidate_masks:
        mask = {n: n not in unfinished for n in TARGETS}
        s, t = a.distribution(mask,0), b.distribution(mask,0)
        if s != t:
            return {"moved": True, "proof": "exact_support_witness", "unfinished": sorted(unfinished),
                    "before_support": support(s), "after_support": support(t)}
    # Binary adjacency alone is insufficient for cyclic fallback. Scan all
    # masks in chunks; sum float64 obstruction in original source-index order.
    shifts = 1 << np.arange(NODES, dtype=np.uint32)
    deps = [active.T.astype(np.uint32) @ shifts for active in (pa,qa)]
    for start in range(1, 1 << NODES, 32768):
        ids = np.arange(start, min(start+32768,1 << NODES), dtype=np.uint32)
        unfinished = (ids[:,None] & shifts) != 0
        sp, sq = [unfinished & ((ids[:,None] & dm) == 0) for dm in deps]
        for r, values in ((sp,p),(sq,q)):
            fallback = ~r.any(axis=1)
            if fallback.any():
                keep = unfinished[fallback]
                obstruction = np.zeros(keep.shape, dtype=np.float64)
                for i in range(NODES):
                    term = values[i].copy()
                    term[i] = 0.
                    obstruction += keep[:,i,None] * term
                obstruction[~keep] = np.inf
                minimum = obstruction.min(axis=1,keepdims=True)
                close = np.zeros_like(keep)
                x,y = obstruction[keep], np.broadcast_to(minimum,keep.shape)[keep]
                close[keep] = abs(x-y) <= np.maximum(1e-12,1e-9*np.maximum(abs(x),abs(y)))
                r[fallback] = close
        diff = np.flatnonzero(np.any(sp != sq, axis=1))
        if len(diff):
            i = diff[0]
            mask = {n: not flag for n,flag in zip(TARGETS, unfinished[i])}
            s,t = a.distribution(mask,0), b.distribution(mask,0)
            assert s != t and support(sp[i]) == support(s) and support(sq[i]) == support(t)
            return {"moved": True, "proof": "exact_support_witness", "unfinished": support(unfinished[i]),
                    "before_support": support(s), "after_support": support(t)}
    return {"moved": False, "proof": "exhaustive_support_equivalence", "masks": 2**NODES-1}


def strict_before(hits,a,b):
    return a in hits and b in hits and hits[a] < hits[b]


def update_memory(hist, ordinal, challenges, hits, before, final):
    movement = None
    records = []
    for challenge in challenges:
        source, target = challenge["pair"]
        record = history_record(hist, (source,target))
        any_hit = source in hits or target in hits
        discriminating = strict_before(hits, source,target)
        record["attempts"] += 1
        record["first_hit_yield"] += int(any_hit)
        record["discriminating_yield"] += int(discriminating)
        record["consecutive_zero_yield"] = 0 if discriminating else record["consecutive_zero_yield"] + 1
        if record["consecutive_zero_yield"] >= MEMORY["zero_yield_attempts_before_cooldown"]:
            record["cooldown_until_world"] = ordinal + MEMORY["cooldown_worlds"]
            record["consecutive_zero_yield"] = 0
        p = final.probability(IDX[source],IDX[target])
        crosses = challenge["evidence_edge_probability_before"] < .5 <= p
        if discriminating and crosses:
            if movement is None:
                movement = signature_movement(before,final)
            if movement["moved"]:
                record["retired"] = True
        records.append(dict(pair_key=challenge["pair_key"], first_hit=any_hit,
                            discriminating=discriminating, crosses=crosses, evidence_edge_after=p,
                            record_after=copy.deepcopy(record)))
    return records, movement or {"moved": None, "proof": "not_needed_no_discriminating_threshold_crossing"}


def witness_update(g, start_prob, hits, mask, enabled):
    witnesses = []
    for i, j in zip(*np.where(blocker_mask(start_prob))):
        a, b = TARGETS[i], TARGETS[j]
        if b in hits and not mask[a]:
            p = g.probability(i,j)
            if enabled:
                g.beta[i*NODES+j] += 1
            witnesses.append({"edge": [a,b], "target_first_step": hits[b],
                              "beta_added": int(enabled), "p_start": float(start_prob[i,j]),
                              "p_after_paired": p, "p_final": g.probability(i,j)})
    return witnesses


class Episode:
    def __init__(self, spec, soft):
        self.seed, self.stream, self.arm, self.ordinal, g, self.history, self.phase = spec
        self.mutable = self.phase == "acquisition"
        self.mode = self.arm.split("_")[0] if self.mutable else "N"
        self.forced = self.phase == "direct_cow"
        self.provider = TargetProvider(g, mutable=self.mutable)
        self.prior = copy.deepcopy(g)
        self.start_prob = probabilities(g)
        self.soft = soft
        self.env = StableEnv(seed=self.seed)
        self.obs = self.env.reset()
        self.reset_rgb = digest(self.obs)
        self.reset_state = reset_fingerprint(self.env,self.obs)
        assert len(self.env.action_names) == 17
        self.mask = {n: bool(self.env._player.achievements[n]) for n in TARGETS}
        assert not any(self.mask.values())
        self.capture = PublicCapture()
        self.au = uniform_sequence(self.seed,self.stream,1,HORIZON)
        self.tu = uniform_sequence(self.seed,self.stream,0,DECISIONS)
        self.actions, self.decisions, self.challenges, self.commits = [], [], [], []
        self.hits, self.used_masks, self.used_pairs = {}, set(), set()
        self.stop, self.start, self.target, self.age = None, time.monotonic(), None, 0
        self.native_return = 0.
        self.select()

    def select(self):
        uniform = float(self.tu[len(self.decisions)])
        target, probe, candidates, distribution = choose(self.provider,self.mask,uniform,self.mode,
                    self.history,self.ordinal,self.used_masks,self.used_pairs,self.soft)
        if self.forced:
            target = COW
        if target is None:
            self.stop = "all_achievements"
            return
        self.target, self.age = target, 0
        self.decisions.append({"start_step": len(self.actions), "mask": dict(self.mask),
             "target": target, "probe": probe, "candidates": candidates, "target_uniform": uniform,
             "ordinary_support": [n for n,v in zip(TARGETS,distribution) if v > 0]})
        if probe and self.mode == "ES":
            self.challenges.append(probe)

    def actor_input(self):
        row = self.capture.capture(self.env,self.obs,self.target,self.age)
        assert set(row) == ACTOR_FIELDS
        assert row["target_onehot22"][IDX[self.target]] == 1
        return row

    def commit(self, trigger):
        if self.mutable:
            self.commits.append(dict(self.provider.update(), step=len(self.actions), trigger=trigger))

    def step(self, action):
        self.obs,reward,done,info = self.env.step(action)
        self.capture.prev = action
        self.actions.append(action)
        self.native_return += float(reward)
        self.age += 1
        step = len(self.actions)
        counts = info["achievements"]
        new = [n for n in TARGETS if not self.mask[n] and counts[n] > 0]
        earlier = tuple(self.hits)
        for n in new:
            self.provider.observe_first_hit(n, earlier)
            self.hits[n] = step
            self.mask[n] = True
        if done:
            self.stop = "native_death" if info["inventory"]["health"] <= 0 else "native_terminal"
        elif self.forced and self.target in new:
            self.stop = "direct_hit"
        elif self.forced and self.age == WINDOW:
            self.stop = "direct_command_timeout"
        elif all(self.mask.values()):
            self.stop = "all_achievements"
        elif step == HORIZON:
            self.stop = "world_action_cap"
        reason = self.stop or ("target_hit" if self.target in new else None)
        if self.age == WINDOW:
            reason = reason or "command_timeout"
        if self.stop:
            self.commit("terminal")
        elif self.age == WINDOW:
            self.commit("window")
        if reason:
            self.decisions[-1].update(end_step=step, reason=reason, target_hit=self.target in new)
            if not self.stop:
                if len(self.decisions) == DECISIONS:
                    self.stop = "decision_cap"
                    self.commit("terminal")
                else:
                    self.select()

    def result(self):
        assert self.stop and len(self.actions) <= HORIZON and len(self.decisions) <= DECISIONS
        g = self.provider.graph
        if self.mutable:
            w = witness_update(g,self.start_prob,self.hits,self.mask,self.arm.endswith("_witness"))
            records,movement = update_memory(self.history,self.ordinal,self.challenges,self.hits,self.prior,g) if self.mode=="ES" else ([],None)
        else:
            w,records,movement = [],[],None
            assert g.to_json() == self.prior.to_json() and not self.commits
        end = probabilities(g)
        return {"phase":self.phase,"arm":self.arm,"seed":self.seed,"ordinal":self.ordinal,"stream":self.stream,
                "reset_rgb_sha256":self.reset_rgb,"reset_state_sha256":self.reset_state,
                "primitive_uniform_sha256":digest(self.au),"decision_uniform_sha256":digest(self.tu),
                "actions":self.actions,"native_steps":len(self.actions),"stop_reason":self.stop,
                "health":int(self.env._player.inventory["health"]),"native_return":self.native_return,
                "decisions":self.decisions,"first_hit_steps":self.hits,"coverage":len(self.hits),
                "cow_before_sword":strict_before(self.hits,COW,SWORD),
                "cow_without_sword":COW in self.hits and SWORD not in self.hits,
                "paired_commits":self.commits,"witnesses":w,"ES_pair_credits":records,
                "ES_signature_movement":movement,"ES_history":copy.deepcopy(self.history),
                "p_sword_cow":float(end[IDX[SWORD],IDX[COW]]),
                "active_cow_blockers":[n for n in TARGETS if n != COW and end[IDX[n],IDX[COW]] > .5],
                "graph_start":self.prior.to_json(),"graph_end":g.to_json(),
                "stable_reorders":self.env.stable_reorders, "seconds":time.monotonic()-self.start}


def run_batch(model, specs, soft, device="cuda"):
    import torch
    ep = [Episode(spec,soft) for spec in specs]
    rows = [e.actor_input() for e in ep]
    hidden = model.initial_hidden(len(ep), device=device)
    with torch.inference_mode():
        while not all(e.stop for e in ep):
            batch = {k: torch.from_numpy(np.stack([r[k] for r in rows])[None]).to(device) for k in rows[0]}
            output = policy_forward(model,batch,hidden)
            hidden = output["final_hidden"]
            probs = output["policy_logits"][0].softmax(-1).cpu().numpy()
            draws = [float(e.au[min(len(e.actions),HORIZON-1)]) for e in ep]
            for i, a in enumerate(inverse_cdf(probs, draws)):
                e = ep[i]
                if not e.stop:
                    e.step(int(a))
                    if not e.stop:
                        rows[i] = e.actor_input()
    return [e.result() for e in ep]


def append(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, allow_nan=False, separators=(",",":"))+"\n")


def run_fit(out, fit, arms, q, soft):
    import torch
    from datetime import datetime, timezone
    out.mkdir(exist_ok=False)
    affinity = set(range(4+10*FITS.index(fit), 14+10*FITS.index(fit)))
    os.sched_setaffinity(0,affinity)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    save(out/"process.json",{"pid":os.getpid(),"fit":fit,"cpu_affinity":sorted(affinity),
         "torch_cpu_threads":torch.get_num_threads(),"acquisition_batch":2*len(arms),
         "frozen_batch":24,"started_utc":datetime.now(timezone.utc).isoformat()})
    t0 = time.monotonic()
    reset_hashes = {}
    def store(name,row):
        assert reset_hashes.setdefault(row["seed"],row["reset_state_sha256"]) == row["reset_state_sha256"]
        append(out/name,dict(row,fit=fit))
    checkpoint = torch.load(HERE/f"controller_{fit}/checkpoint.pt",map_location="cpu",weights_only=False)
    assert checkpoint["seed"] == fit and checkpoint["completed_updates"] == 4000 and tuple(checkpoint["target_order"]) == TARGETS
    model = make_model().cuda().eval()
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    chains = [(stream,arm,new_graph(q),{}) for stream in range(2) for arm in arms]
    for k in range(16):
        specs = [(ACQ[s][k],s,arm,k+1,g,h,"acquisition") for s,arm,g,h in chains]
        rows = run_batch(model,specs,soft)
        for row in rows:
            store("acquisition.jsonl",row)
        print(json.dumps({"fit":fit,"phase":"acquisition","map_ordinal":k+1,
                          "steps":sum(r["native_steps"] for r in rows),"seconds":time.monotonic()-t0}),flush=True)
    for s,arm,g,h in chains:
        append(out/"frozen_graphs.jsonl",{"fit":fit,"stream":s,"arm":arm,"graph":g.to_json(),"ES_history":h})
    for s,arm,g,_ in chains:
        rows = run_batch(model,[(seed,s,arm,k+1,g,{},"frozen") for k,seed in enumerate(EVAL)],soft)
        for row in rows:
            store("evaluation.jsonl",row)
        print(json.dumps({"fit":fit,"phase":"frozen","arm":arm,"stream":s,
                          "steps":sum(r["native_steps"] for r in rows),"seconds":time.monotonic()-t0}),flush=True)
    if arms == MINIMUM:
        rows = run_batch(model,[(seed,0,"direct_cow",k+1,new_graph(q),{},"direct_cow")
                               for k,seed in enumerate(EVAL)],soft)
        for row in rows:
            store("direct_cow.jsonl",row)
    save(out/"completion.json",{"fit":fit,"actual_seconds":time.monotonic()-t0,
                                "reset_fingerprints":reset_hashes})
    return reset_hashes


def formal(out):
    import torch
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    dev = {}
    for fit in FITS:
        folder = HERE / f"controller_{fit}"
        d, receipt = read(folder/"forced.json"), read(folder/"complete.json")
        assert d["checkpoint_sha256"] == receipt["checkpoint_sha256"] == sha(folder/"checkpoint.pt")
        assert receipt["updates"] == 4000 and receipt["positions"] == 4000*256
        assert "inverse" in d["action_selection"].lower() and d["stable_object_enumeration"]
        assert {(r["seed"],r["target"]) for r in d["rows"]} == {(s,t) for s in DEV for t in (COW,SWORD)}
        assert len(d["rows"]) == 64 and d["hits"][COW] == sum(r["hit"] for r in d["rows"] if r["target"]==COW)
        dev[fit] = d
    expanded = max(d["hits"][COW] for d in dev.values()) >= 3
    arms = EXPANDED if expanded else MINIMUM
    allseeds = TRAIN + DEV + ACQ[0] + ACQ[1] + EVAL + SMOKE
    assert len(set(allseeds)) == len(set(hash((s,1))%(2**31-1) for s in allseeds)) == len(allseeds)
    q,soft = load_prior()
    out.mkdir(exist_ok=False)
    src = [Path(__file__), HERE/"neural22.py", GRAPH_SRC, FRONTIER_SRC, FRONTIER_SRC.with_name("protocol.json"),
           Path(crafter.__file__).with_name("env.py"),Path(crafter.__file__).with_name("engine.py"),
           Path(crafter.__file__).with_name("objects.py"),Path(crafter.__file__).with_name("worldgen.py"),
           FORMAL_SRC/"pc3_v9_observation_consistent/model.py"] + PRIOR_PATHS
    save(out/"protocol.json",{"engine":"native, stable spawn-order balance enumeration only",
         "sources":{str(p):sha(p) for p in src},"fits":list(FITS),"device":torch.cuda.get_device_name(),
         "fit_checkpoint_hashes":{str(k):v["checkpoint_sha256"] for k,v in dev.items()},
         "dev_diagnostic_hashes":{str(k):sha(HERE/f"controller_{k}/forced.json") for k in FITS},
         "dev_hits":{str(k):v["hits"] for k,v in dev.items()},"threshold":3,"expanded":expanded,"arms":arms,
         "acquisition_seeds":ACQ,"frozen_seeds":EVAL,"direct_cow_seeds":[] if expanded else EVAL,
         "immutable_frozen_selection":"ordinary in all arms","optimizer_steps":0,
         "target_order":TARGETS,"prior":{f"{a}->{b}":v for (a,b),v in q.items()},
         "unanimous_soft":[list(v) for v in sorted(soft)],"ES_history_config":MEMORY,
         "caps":[HORIZON,WINDOW,DECISIONS],"public_only_fields":sorted(ACTOR_FIELDS),
         "paired_commit_timing":"192-action full command windows and episode terminal, ties excluded",
         "age_normalization":"training adapter min(age,1000)/1000",
         "sampling":"torch float32 softmax then inverse CDF, NumPy SeedSequence([map,stream,kind,41101999]); "
                    "action by primitive step; target by decision; draws shared across arms and fits, not streams",
         "train_dev_test_seed_and_derived_world_seed_disjoint":True,
         "parallelism":"two spawned GPU workers partitioned by fit; disjoint CPU ranges and artifacts; fixed fit-order merge"})
    t0 = time.monotonic()
    reset_hashes = {}
    fit_outs = [out/f"fit_{s}" for s in FITS]
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context("spawn")) as pool:
        jobs = [pool.submit(run_fit,d,s,arms,q,soft) for d,s in zip(fit_outs,FITS)]
        for j in jobs:
            for seed,digest_value in j.result().items():
                assert reset_hashes.setdefault(seed,digest_value) == digest_value
    expected = {"acquisition.jsonl":len(FITS)*len(arms)*2*16,"evaluation.jsonl":len(FITS)*len(arms)*2*24,
                "frozen_graphs.jsonl":len(FITS)*len(arms)*2}
    if not expanded:
        expected["direct_cow.jsonl"] = len(FITS)*24
    for name,n in expected.items():
        total = 0
        with (out/name).open("x") as f:
            for fit_dir in fit_outs:
                with (fit_dir/name).open() as src:
                    for ln in src:
                        f.write(ln)
                        total += 1
        assert total == n
    save(out/"completion.json",{"expanded":expanded,"arms":arms,"row_counts":expected,
         "seconds":time.monotonic()-t0,"reset_fingerprints":reset_hashes,
         "sha256":{n:sha(out/n) for n in (*expected,"protocol.json")}})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=("formal",))
    p.add_argument("--out",type=Path,default=HERE/"selector22_formal")
    args = p.parse_args()
    import torch
    os.sched_setaffinity(0,set(range(4,24)))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    formal(args.out)


if __name__ == "__main__":
    main()
