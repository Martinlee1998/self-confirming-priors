"""Compare numerical-control anchors and a separate B20 implementation."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parents[2]/"revision/final/uncertainty"
READ = lambda f: json.loads(f.read_bytes())


def original(result, public):
    count=0
    for method,path in (("map","b9a_paired_map_uncertainty.json"),("proposal","b9a_proposal_uncertainty.json")):
        data=READ(public/path)
        for w in ("A","E"):
            ref=data[w]["contrasts"] if method=="map" else data[w]
            for k,v in ref.items():
                label,metric=k.split(":")
                a,b=label.split("-")
                name=a+"_64 - "+(b if b=="fixed" else b+"_64")
                old=result[w]["contrasts"][name][metric]
                assert abs(old["delta"]-v["mean"])<1e-12
                assert all(abs(x-y)<1e-12 for x,y in zip(old[method+"_ci95"],v["ci95"],strict=True))
                count+=1
    assert count==24
    return count


def exact(xs):
    samples=sorted(sum(x)/4 for x in product(xs,repeat=4))
    def q(p):
        offset=255*p
        i=int(offset)
        return samples[i]+(offset-i)*(samples[i+1]-samples[i])
    return sum(xs)/4,[q(.025),q(.975)]


def on_b(grid, root, independent):
    metrics=dict(placement="placement",coverage="coverage",cow="cow",requests="requests",
                 episode_request="requested",stone_collected="stone",decisions="decisions")
    def label(a):
        if a=="initial": return "fixed"
        return a if a in grid else a+"_64"
    reference=READ(independent)
    with (root/"B_cells.csv").open(encoding="utf8") as f:
        data=list(csv.DictReader(f))
    counted=0
    for name,entry in reference["totals"].items():
        test=grid[label(name)]
        assert entry["episodes"]==test["episodes"]==1024
        for key,ours in metrics.items():
            assert entry["totals"][key]==test["metrics"][ours]["total"]
            counted+=1
    def perfit(a,key):
        rows=[r for r in data if r["arm"]+("_"+r["cut"] if r["cut"]!="0" else "")==label(a)]
        assert len(rows)==16
        return [sum(int(r[key]) for r in rows if r["fit"]==str(fit))/256 for fit in range(42110001,42110005)]
    checks=0
    for pair,entry in reference["paired_contrasts"].items():
        a,b=pair.split(" vs ")
        for key in ("placement","coverage","cow","requests","episode_request"):
            left,right=perfit(a,metrics[key]),perfit(b,metrics[key])
            avg,ci=exact([x-y for x,y in zip(left,right,strict=True)])
            z=entry["delta_per_row"][key]
            assert avg==z["mean"] and ci==z["ci95"], (pair,key)
            checks+=1
    assert counted==140 and checks==125
    return dict(B_aggregate_values=counted,B_paired_effects_and_fit_intervals=checks)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=HERE/"analysis")
    p.add_argument("--public",type=Path,default=PUBLIC)
    p.add_argument("--independent",type=Path,default=HERE.parent/"edge_audit/native22_independent.json")
    args=p.parse_args()
    if not __debug__: raise RuntimeError("Run without -O")
    result={w:READ(args.results/(w+"_summary.json")) for w in ("A","E","B")}
    report=dict(AE_public_effects_and_intervals=original(result,args.public),
                **on_b(result["B"]["outcomes"],args.results,args.independent))
    print(json.dumps(report))
