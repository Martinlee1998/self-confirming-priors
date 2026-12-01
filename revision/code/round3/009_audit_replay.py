"""Offline check of the native replay observer, including repeated physical command windows."""
import collections as co,gzip,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read_jsonl(p):
    with gzip.open(p,"rt",encoding="utf8") as f:
        for line in f:yield json.loads(line)
def audit():
    receipt=json.loads((HERE/"mechanics_replay.json").read_text()); obs=HERE/"mechanics_observer.jsonl.gz"
    assert hashlib.sha256(obs.read_bytes()).hexdigest()==receipt["traces_digest"]
    contexts={};unique=set();states=set()
    goals=("place_table","make_wood_sword","make_wood_pickaxe")
    for name in ("complex","complex_witness"):
        for fit in (41101001,41101002):
            for r in read_jsonl(HERE/f"{name}_{fit}/trajectories.jsonl.gz"):
                if r["phase"]!="frozen":continue
                base=(fit,r["stream"],r["seed"],r["condition"],r["arm"])
                unique.add((r["seed"],bytes(r["actions"])))
                for j,d in enumerate(r["decisions"]):
                    for g in goals:
                        if g!=d["target"] and g not in d["ordinary_support"]:continue
                        k=(*base,j,g);assert k not in contexts
                        contexts[k]=(d,bytes(r["actions"][:d["end_step"]]))
    groups=co.defaultdict(co.Counter);windows=co.defaultdict(set);source_maps=co.defaultdict(set)
    for z in read_jsonl(obs):
        g=z["target"];k=tuple(z[x] for x in ("fit","stream","seed","condition","arm","decision","target"))
        d,actions=contexts.pop(k)
        assert z["step"]==d["start_step"] and z["end_step"]==d["end_step"]
        assert z["support"]==(g in d["ordinary_support"]) and z["selected"]==(g==d["target"])
        assert z["stock_ok"]==(z["wood"]>=(2 if g=="place_table" else 1))
        space=(z["front_empty"] and z["front_terrain"] in ("grass","sand","path")) if g=="place_table" else z["nearby_table"]
        assert space==z["space_ok"] and z["ready_start"]==(space and z["stock_ok"] and z["awake_for_action"])
        assert z["requested_hit"]==(z["selected"] and d["target_hit"])
        if z["selected"]:
            windows[g].add((z["seed"],actions,z["step"],z["end_step"]))
            source_maps[g].add(z["seed"])
        c=groups[g];c["offered"]+=z["support"];c["issued"]+=z["selected"];c["issued_hit"]+=z["requested_hit"]
        c["issued_ready_start"]+=z["selected"] and z["ready_start"];c["issued_ready_somewhere"]+=z["first_ready_state_step_within_issued"] is not None
    assert not contexts and len(unique)==receipt["unique_seed_action_sequences"]==167
    assert sum(len(s) for _,s in unique)==receipt["replayed_native_actions"]
    for g in goals:
        for k,v in groups[g].items():assert receipt["summaries"][g][k]==v
    return {"pass":True,"all_offered_or_issued_rows_matched":True,"goal_summaries":dict(groups),
            "distinct_issued_seed_command_windows":{g:len(windows[g]) for g in goals},"distinct_issued_maps":{g:len(source_maps[g]) for g in goals}}
if __name__=="__main__":
    out=HERE/"mechanics_offline_check.json";v=audit()
    if out.exists():assert json.loads(out.read_text())==v
    else:out.write_text(json.dumps(v,indent=2)+"\n")
    print(json.dumps(v))
