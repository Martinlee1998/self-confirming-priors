"""Pair removal of the new incoming placement block with removal of witnessed false edges."""
import argparse
from pathlib import Path
import sys

import native22 as base
from native22 import e, torch, N, ES, READ, edit_graph, commit, b_runtime

INCOMING = {(x,"place_stone") for x in ("collect_wood","place_table","make_wood_pickaxe","collect_stone")}


def active(g, edge):
    i=e.IDX[edge[0]]*22+e.IDX[edge[1]]
    return g["alpha"][i]/(g["alpha"][i]+g["beta"][i]) > .5


def bundle_graphs(root, actor, original, cuts, edgefile):
    assert cuts==[64]
    frozen={(r["stream"],r["arm"],r["cut"]):r["graph"] for r in READ(root/"frozen_graphs.json")}
    witnesses={}
    for r in READ(edgefile)["records"]:
        if r["actor"]==actor and r["cut"]==64:
            key=r["stream"],r["arm"]
            assert key not in witnesses
            witnesses[key]={tuple(edge) for edge in r["drop_edges"]}
            assert len(witnesses[key])==len(r["drop_edges"]) and not INCOMING & witnesses[key]
    assert len(witnesses)==8
    result={}
    for s in range(4):
        assert original==frozen[s,"initial",0]
        for arm in (N,ES):
            g=frozen[s,arm,64]
            found={(x,"place_stone") for x in e.TARGETS if x!="place_stone"
                   and active(g,(x,"place_stone")) and not active(original,(x,"place_stone"))}
            assert not found or found==INCOMING, (actor,s,arm,found)
            false=witnesses[s,arm]
            assert all(active(g,k) and not active(original,k) for k in false)
            for suffix,edges in (("_restore_incoming",found),("_restore_incoming_drop_spurious",found|false)):
                updated=edit_graph(g,original,sorted(edges))
                assert not any(active(updated,k) for k in edges)
                result[s,arm+suffix,64]=updated
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--edges",type=Path,default=base.HERE/"intervention_edges.json")
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    a.mode="smoke" if a.smoke else "intervene"
    a.wave="B"
    a.cuts=[64]
    a.controls=False
    out=a.out.resolve()
    assert out.is_relative_to(base.HERE) and out!=base.HERE and not sys.flags.optimize
    assert 1 <= a.workers <= 12 and 1 <= a.batch <= 192
    info=base.source("B",a.fit)
    assert (e.HORIZON,e.WINDOW,e.DECISIONS)==(1024,192,24)
    base.interventions=bundle_graphs
    e.Episode=base.GatedEpisode
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pool=base.bind_pool(base.CachedPool(a.workers,max(48,a.batch),max_reset_states=64))
    try:
        torch.cuda.set_per_process_memory_fraction(.13)
        model=base.graph_panel.TIMING.checkpoint(info[0],20000)
        model.requires_grad_(False)
        out.mkdir(parents=True,exist_ok=True)
        commit(out/"contract.json",dict(mode=a.mode,intervention="incoming_x_witnessed",wave=a.wave,
               fit=a.fit,checkpoint_sha256=info[4],eval_chunk=a.batch,cuts=a.cuts,
               width=32,native_steps=1024,target_window=192,decision_limit=24,
               incoming=[list(x) for x in sorted(INCOMING)],inactive_noop=True,
               edges_sha256=b_runtime.sha(a.edges),target_order=list(e.TARGETS),
               code_sha256={n:b_runtime.sha(base.HERE/n) for n in ("bundle22.py","native22.py")},
               training_updates=0,provider_calls=0,
               software=dict(torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
               cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
               matmul_precision=torch.get_float32_matmul_precision(),
               cudnn_tf32=torch.backends.cudnn.allow_tf32,matmul_tf32=torch.backends.cuda.matmul.allow_tf32)))
        base.compute(a,base.FixedWidthActor(model,32),pool,out,info)
    finally:
        pool.close()


if __name__=="__main__":
    main()
