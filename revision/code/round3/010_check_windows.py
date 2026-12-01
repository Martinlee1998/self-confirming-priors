"""Verify the prose's precise resource-plus-station statement, even if asleep."""
from pathlib import Path
import json
from replay_feasibility import E,snap,read_rows
HERE=Path(__file__).resolve().parent
def run():
    ids=set();result=[]
    for r in read_rows():
        for d in r["decisions"]:
            if d["target"] not in ("place_table","make_wood_sword"):continue
            st,en=d["start_step"],d["end_step"]
            k=(r["seed"],bytes(r["actions"][:en]),st,en,d["target"])
            if k in ids:continue
            ids.add(k);env=E.StableEnv(seed=r["seed"]);env.reset()
            states=[]
            for i,a in enumerate(k[1]):
                if i>=st:states.append(snap(env))
                env.step(a)
            if hasattr(env,"close"):env.close()
            rec={"target":d["target"],"seed":r["seed"],"start":st,"end":en,"initial_wood":states[0][0],"max_wood":max(x[0] for x in states),
                 "saw_wood_and_near_table_ignoring_sleep":any(x[0]>=1 and x[3] for x in states),"ever_sleep_locked":any(not x[4] for x in states),"hit":d["target_hit"]}
            if d["target"]=="make_wood_sword":assert not rec["saw_wood_and_near_table_ignoring_sleep"] and not rec["hit"]
            else:assert rec["initial_wood"]<2<=rec["max_wood"] and rec["hit"]
            result.append(rec)
    assert len(result)==4
    dest=HERE/"window_fact_check.json"
    if dest.exists():assert json.loads(dest.read_text())==result
    else:dest.write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
if __name__=="__main__":run()
