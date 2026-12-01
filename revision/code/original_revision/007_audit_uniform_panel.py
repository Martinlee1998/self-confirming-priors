"""Compare symmetric learning with a fixed policy on the common Study 2 bank."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import statistics as st

TARGETS="ABCDE"
ARMS=("S","N","U")
PAIRS=(("S","U"),("N","S"),("N","U"))


def supports(graph):
    a,b=graph["alpha"],graph["beta"]
    def prob(i,j): return a[i*5+j]/(a[i*5+j]+b[i*5+j])
    different=0
    for mask in range(1,32):
        pending=[i for i in range(5) if mask & (1<<i)]
        allowed=[j for j in pending if not any(prob(i,j)>.5 for i in pending if i!=j)]
        if not allowed:
            obstruction={j:sum(prob(i,j) for i in pending if i!=j) for j in pending}
            lowest=min(obstruction.values())
            allowed=[j for j in pending if abs(obstruction[j]-lowest)<1e-12]
        different+=allowed!=pending
    return different


def main(root, dest):
    summary={}
    for fixture,acq0,eval0 in (("P1",1300001,1310001),("P2",1320001,1330001)):
        chains=[]; per_world={}; count=Counter()
        for ctrl,stream in itertools.product(range(2026081911,2026081915),range(2)):
            folder=root/"output"/fixture/f"controller_{ctrl}"/f"stream_{stream}"
            initial=None; last=None; scores=[]
            for phase,bank in (("acquisition",range(acq0,acq0+40)),("evaluation",range(eval0,eval0+100))):
                for world in bank:
                    f=folder/phase/f"world_{world}.json"
                    if not f.is_file(): raise ValueError(f"Panel not complete: {f}")
                    r=json.loads(f.read_text())
                    assert r["identity"]==[fixture,ctrl,stream,world] and r["phase"]==phase and r["target_window"]==1000
                    before,after=r["graphs_before"],r["graphs_after"]
                    if initial is None:
                        initial=before
                        assert set(initial["S"]["alpha"]+initial["S"]["beta"])=={1}
                    if last is not None: assert last==before
                    assert before["U"]==after["U"]==initial["U"]
                    assert bool(r["frozen"])==(phase=="evaluation")
                    if phase=="evaluation": assert before==after
                    if any(r["arms"][a]["optimizer_steps"] for a in ARMS): raise ValueError("Unfrozen controller")
                    # Check the WHOLE support, not just equal probability among nonzero entries.
                    u=r["arms"]["U"]
                    for e in u["selection_events"]:
                        unfinished=[u["first_hit_steps"][t] is None or u["first_hit_steps"][t]>e["step"] for t in TARGETS]
                        n=sum(unfinished); wanted=[1/n if y else 0. for y in unfinished]
                        assert all(abs(x-y)<1e-12 for x,y in zip(wanted,e["distribution"],strict=True))
                        if e["target"] is not None: assert unfinished[TARGETS.index(e["target"])]
                        count["uniform_selection_events"]+=1
                    if phase=="evaluation":
                        vals=tuple(r["arms"][a]["R"] for a in ARMS);scores.append(vals)
                        per_world.setdefault(world,[]).append(vals)
                    count[phase]+=1
                    last=after
            means=dict(zip(ARMS,map(st.mean,zip(*scores))))
            chains.append({"controller":ctrl,"stream":stream,"frozen_R":means,
                           "S_changed_counts":any(last["S"][k]!=initial["S"][k] for k in ("alpha","beta")),
                           "masks_S_differs_from_fixed_U_out_of_31":supports(last["S"])})
        assert all(len(v)==8 for v in per_world.values()) and len(chains)==8
        mean={a:st.mean(c["frozen_R"][a] for c in chains) for a in ARMS}
        contrasts={}
        for left,right in PAIRS:
            l,r=ARMS.index(left),ARMS.index(right)
            values=[st.mean(x[l]-x[r] for x in rows) for rows in per_world.values()]
            se=st.stdev(values)/len(values)**.5; delta=st.mean(values)
            by_ctrl=[st.mean(c["frozen_R"][left]-c["frozen_R"][right] for c in chains if c["controller"]==i) for i in range(2026081911,2026081915)]
            contrasts[f"{left}-{right}"]={"delta":delta,"paired_world_t95_conditional":[delta-1.984217*se,delta+1.984217*se],
                                        "controller_means_in_published_order":by_ctrl}
        summary[fixture]={"chain_count":8,"controller_count":4,"streams_per_controller":2,"distinct_evaluation_worlds":100,
                          "records":dict(count),"mean_frozen_R":mean,"paired_contrasts":contrasts,"chains":chains,
                          "scope":"95% intervals summarize world sampling on these 4 controllers/8 acquired graphs, not uncertainty across newly trained policies. The 31 masks include hypothetical states, not an occupancy-weighted measure."}
    dest.write_text(json.dumps(summary,indent=2)+"\n"); print("Matched panels and full uniform support passed.")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    x=p.parse_args();main(x.root,x.out)
