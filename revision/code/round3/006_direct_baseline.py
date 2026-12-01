"""Pair the no-training projected scheduler directly with the adaptive fresh-proposal pipeline."""
import collections as co,gzip,json
from pathlib import Path
import audit_panel as a
HERE=Path(__file__).resolve().parent
def endpoints(part,arm):
    out={}
    for fit in a.FITS:
        with gzip.open(HERE/f"{part}_{fit}/trajectories.jsonl.gz","rt") as f:
            for line in f:
                r=json.loads(line)
                if r["phase"]!="frozen" or r["arm"]!=arm:continue
                assert r["stream"]==0
                key=(fit,r["condition"],r["seed"]);assert key not in out
                out[key]=(tuple(r[x] for x in ("reset_state_sha256","decision_uniform_sha256","primitive_uniform_sha256")),
                         int("eat_cow" in r["first_hit_steps"]),len(r["first_hit_steps"]))
    return out
def signed(a,b):return "gain" if b>a else "loss" if a>b else "tie"
def compute():
    x=endpoints("fresh","projected_fixed");y=endpoints("closed","type_witness")
    assert set(x)==set(y) and len(x)==288
    cells=co.defaultdict(lambda:{"cow":[0,0],"coverage_sum":[0,0],"map_contrasts":{"cow":co.Counter(),"coverage_sum":co.Counter()}})
    for k in x:
        assert x[k][0]==y[k][0]
        m=cells["|".join(map(str,k[:2]))]
        for j,name in enumerate(("cow","coverage_sum"),1):
            u,v=x[k][j],y[k][j]
            m[name][0]+=u;m[name][1]+=v;m["map_contrasts"][name][signed(u,v)]+=1
    assert len(cells)==12
    return {"contrast":"frozen adaptive type-informed-probe+witness minus immutable all-soft projected baseline; same fresh proposal and heldout map, no acquired baseline and 16 prior interaction maps per adaptive chain",
           "matched_rows":len(x),"distinct_heldout_maps":len({k[-1] for k in x}),"paired_fit_proposal_cells":12,
           "cell_counts":{n:dict(co.Counter(signed(*c[n]) for c in cells.values())) for n in ("cow","coverage_sum")},"cells":dict(cells)}
if __name__=="__main__":
    r=compute();a.output(HERE/"direct_baseline.json",r);print(r["cell_counts"])
