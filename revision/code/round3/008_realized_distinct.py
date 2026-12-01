"""How many distinct realized (not all-state) schedules do the six new graphs induce on the common maps?"""
from collections import defaultdict
from pathlib import Path
import gzip,hashlib,json
import audit_panel as audit
HERE=Path(__file__).resolve().parent
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def calc():
    result={}
    for fit in audit.FITS:
        d=defaultdict(dict)
        with gzip.open(HERE/f"fresh_{fit}/trajectories.jsonl.gz","rt") as f:
            for line in f:
                r=json.loads(line); assert r["phase"]=="frozen" and r["stream"]==0
                events=[(x["start_step"],x["target"],x["end_step"]) for x in r["decisions"]]
                d[r["condition"],r["arm"]][r["seed"]]=(digest((r["actions"],events,r["first_hit_steps"])),
                    digest([(x["mask"],x["ordinary_support"]) for x in r["decisions"]]))
        for arm in ("raw_fixed","projected_fixed"):
            for j,measure in [(0,"command_and_action_trajectory"),(1,"realized_ordinary_support_trace")]:
                groups=defaultdict(list)
                for (name,a),by in d.items():
                    if a!=arm:continue
                    assert set(by)==set(range(41304000,41304024))
                    groups[digest([(s,by[s][j]) for s in sorted(by)])].append(name)
                result[f"{fit}|{arm}|{measure}"]=list(groups.values())
                assert sum(map(len,groups.values()))==6
    return result
if __name__=="__main__":
    r=calc();audit.output(HERE/"realized_distinct.json",r);print(json.dumps(r,indent=1))
