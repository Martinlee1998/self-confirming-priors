"""Unscored KATs only: synthetic event cases plus four engineering seeds."""
import argparse
import copy
import inspect
import json
import os
import time
from types import SimpleNamespace

import numpy as np

from eval_selector22 import (
    ACTOR_FIELDS, COW, IDX, MEMORY, SMOKE, SWORD, TARGETS, WINDOW, Episode,
    PublicCapture, TargetProvider, choose, inverse_cdf, load_prior, new_graph,
    probabilities, run_batch, save, sha, signature_movement, update_memory, witness_update,
    HERE, FITS, make_model,
)


def test_graph():
    q, soft = load_prior()
    assert np.isclose(q[SWORD,COW],.6) and (SWORD,COW) in soft
    mask = {n: n not in (COW,SWORD) for n in TARGETS}
    bare = new_graph({(SWORD,COW):.6})
    p = TargetProvider(bare,mutable=True)
    assert p.select(mask,0,.5)==SWORD
    history = {}
    for world in (1,2,3):
        used_m, used_p = set(),set()
        target, probe, offers, _ = choose(p,mask,.5,"ES",history,world,used_m,used_p,soft)
        assert target == COW and tuple(probe["pair"]) == (COW,SWORD)
        assert choose(p,mask,.5,"ES",history,world,used_m,used_p,soft)[0] == SWORD
        # A cow-only hit is both a real counterexample and zero paired yield.
        credits,_ = update_memory(history,world,[probe],{COW:1},bare,bare)
        assert credits[0]["first_hit"] and not credits[0]["discriminating"]
    assert history[probe["pair_key"]]["cooldown_until_world"] == 6
    for world in (4,5,6):
        assert choose(p,mask,.5,"ES",history,world,set(),set(),soft)[0] == SWORD
    assert choose(p,mask,.5,"ES",history,7,set(),set(),soft)[0] == COW
    assert choose(p,mask,.5,"type",history,4,set(),set(),soft)[0] == COW
    assert choose(p,mask,.5,"type",history,4,set(),set(),set())[0] == SWORD

    start = probabilities(bare)
    no_sword = dict(mask, **{COW:True,SWORD:False})
    g = copy.deepcopy(bare)
    untouched = g.to_json()
    w = witness_update(g,start,{COW:1},no_sword,False)
    assert w[0]["beta_added"] == 0 and g.to_json() == untouched
    w = witness_update(g,start,{COW:1},no_sword,True)
    assert w[0]["beta_added"] == 1
    assert g.probability(IDX[SWORD],IDX[COW]) < .6 and g.probability(IDX[COW],IDX[SWORD]) == .01
    assert witness_update(g,start,{COW:1,SWORD:2},dict(no_sword,**{SWORD:True}),True)==[]

    old = new_graph({(SWORD,COW):.6,(COW,SWORD):.45})
    new = copy.deepcopy(old)
    p = TargetProvider(new,mutable=True)
    _,probe,_,_ = choose(p,mask,.1,"ES",{},1,set(),set(),soft)
    for _ in range(2):
        p.observe_first_hit(COW,())
        p.observe_first_hit(SWORD,(COW,))
        p.update()
    assert np.isclose(new.probability(IDX[SWORD],IDX[COW]),.50)
    assert new.probability(IDX[COW],IDX[SWORD]) > .50
    h = {}
    for hits in ({COW:1,SWORD:1},{COW:2,SWORD:1}):
        c,m = update_memory(h,1,[probe],hits,old,new)
        assert not c[0]["discriminating"] and m["moved"] is None
    c,m = update_memory(h,2,[probe],{COW:1,SWORD:2},old,new)
    assert c[0]["record_after"]["retired"] and m["moved"]
    assert choose(TargetProvider(old,mutable=True),mask,.1,"ES",h,100,set(),set(),soft)[0]==SWORD

    # Same binary adjacency, genuinely different numeric cyclic fallback.
    x = new_graph({(SWORD,COW):.6,(COW,SWORD):.8})
    y = new_graph({(SWORD,COW):.8,(COW,SWORD):.6})
    assert signature_movement(x,y)["moved"]
    assert not signature_movement(new_graph({(SWORD,COW):.6}),new_graph({(SWORD,COW):.7}))["moved"]
    np.testing.assert_array_equal(inverse_cdf(np.asarray([[.125,.375,.5]]*3),
                                             [.124,.125,.5]), [0,1,2])
    return {"prior":True,"ordinary":True,"ES_pair_direction":True,"ES_same_world_reuse_blocked":True,
            "type_gated":True,"ES_three_world_cooldown":True,"ES_threshold_retirement":True,
            "ES_cyclic_signature":True,"witness_noninverse":True,"inverse_CDF":True}


def test_episode():
    q, soft = load_prior()
    g = new_graph(q)
    e = Episode((SMOKE[0],0,"N_paired",1,g,{},"acquisition"),soft)
    first = e.actor_input()
    assert set(first) == ACTOR_FIELDS and first["episode_boundary"]
    assert first["pixels"].shape == (64,64,3) and first["hud16"].shape == (16,)
    assert first["target_onehot22"].shape == (22,) and first["target_onehot22"].sum() == 1
    assert "NativeReadOnlyView" not in inspect.getsource(PublicCapture)
    real = Episode((SMOKE[0],0,"N_paired",1,new_graph(q),{},"frozen"),soft)
    assert real.reset_state == e.reset_state
    for _ in range(4):
        # Same real native noop trajectory under physically identical resets
        # and stable enumeration; no outcome labels/teacher are involved.
        real.step(0); e.step(0)
        assert np.array_equal(real.obs,e.obs)
    later = e.actor_input()
    assert not later["episode_boundary"] and later["prev_action"] == 0

    # Synthetic public transition injections test all graph/ordering branches;
    # these never enter scientific or competence scores.
    g = new_graph({})
    e = Episode((SMOKE[1],0,"N_paired",1,g,{},"acquisition"),soft)
    e.target = "eat_plant"; e.age = WINDOW-2
    original = g.to_json()
    counts = {n:0 for n in TARGETS}
    def fake_step(_):
        return e.obs,0.,False,{"achievements":counts,"inventory":{"health":9}}
    e.env = SimpleNamespace(step=fake_step)
    counts[COW]=counts[SWORD]=1
    e.step(0)
    assert g.to_json()["alpha"] == original["alpha"] and not any(g.pending_positive)
    counts["eat_plant"]=1
    e.step(0)
    assert e.commits[-1]["trigger"] == "window"
    assert g.alpha[IDX[COW]*22+IDX["eat_plant"]] == 1.1
    assert g.beta[IDX["eat_plant"]*22+IDX[COW]] == 10.9
    assert g.alpha[IDX[COW]*22+IDX[SWORD]] == .1
    assert g.beta[IDX[SWORD]*22+IDX[COW]] == 9.9
    return {"actor_feature_allowlist":True,"target_id":True,"public_delta":True,"stable_reset":True,
            "stable_native_actions":True,"same_step_ties_do_not_update":True,"window_commit":True}


def test_gpu(checkpoint=None):
    import torch
    q, soft = load_prior()
    if checkpoint:
        model = make_model().cuda().eval()
        ck = torch.load(checkpoint,map_location="cpu",weights_only=False)
        model.load_state_dict(ck["model"])
    else:
        model = make_model().cuda().eval()
    g = new_graph(q)
    before = g.to_json()
    specs = [(s,0,"KAT_direct_cow",k,g,{},"direct_cow") for k,s in enumerate(SMOKE)]
    specs += [specs[0]]
    start = time.monotonic()
    rows = run_batch(model,specs,soft)
    assert g.to_json() == before and all(not r["paired_commits"] for r in rows)
    # Reorder count monitors pre-sort input container ordering, not dynamics.
    keys = set(rows[0])-{"seconds","stable_reorders"}
    assert all(rows[0][k]==rows[-1][k] for k in keys), [k for k in keys if rows[0][k]!=rows[-1][k]]
    return {"actual_native_GPU_network_actions":sum(r["native_steps"] for r in rows),"paired_duplicate_lanes":True,
            "readonly_graph":True,"elapsed_seconds":time.monotonic()-start,"scored":False,
            "checkpoint_sha256":sha(checkpoint) if checkpoint else None}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--gpu",action="store_true")
    parser.add_argument("--loaded",action="store_true")
    args=parser.parse_args()
    receipt={"scored":False,**test_graph(),**test_episode()}
    if args.gpu:
        import torch
        os.sched_setaffinity(0,{4,5,6,7})
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        receipt.update(test_gpu(HERE/f"controller_{FITS[0]}/checkpoint.pt" if args.loaded else None))
    out=HERE/("selector22_kat_gpu_loaded.json" if args.loaded else "selector22_kat_gpu.json" if args.gpu else "selector22_kat.json")
    assert not out.exists()
    save(out,receipt);print(json.dumps(receipt))
