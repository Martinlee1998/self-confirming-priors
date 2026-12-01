"""Consolidate disjoint phase costs; mean is already inside types, not an extra job."""
import datetime as dt,json
from pathlib import Path
import audit_panel as a
HERE=Path(__file__).resolve().parent
def summarize():
    rows={};starts=[];ends=[]
    for kind in ("types","closed","complex"):
        root=HERE if kind!="complex" else HERE.parent/"complex_structures"
        report=a.read(root/f"{kind}_independent.json")
        for label,data in report["cost"].items():
            assert label not in rows
            base=root/label;stop=(base/"complete.json").stat().st_mtime
            start=stop-data["seconds"]
            rows[label]={**data,"completion_utc":dt.datetime.fromtimestamp(stop,dt.timezone.utc).isoformat()}
            starts.append(start);ends.append(stop)
    out={"scope":"Native type and controlled scaffold policy experiments only. Mean panel subset NOT counted again. Archived acquisition comparators NOT included.",
         "formal_episodes":sum(x["episodes"] for x in rows.values()),"formal_native_primitive_steps":sum(x["actions"] for x in rows.values()),
         "sum_concurrent_job_seconds_not_wall":sum(x["seconds"] for x in rows.values()),"approx_first_start_to_last_finish_seconds":max(ends)-min(starts),
         "distinct_source_seeds":160,"distinct_formal_frozen_evaluation_maps":48,"seeds_count":"32 reused archived acquisition, 16 fresh natural-proposal acquisition, 64 controlled acquisition, 24 natural heldout and 24 controlled heldout",
         "additional_optimizer_steps":0,"additional_provider_calls_by_this_runner":0,"unscored_gpu_smoke_native_actions":472,
         "pipeline_job_costs":rows}
    assert out["formal_episodes"]==5728
    return out
if __name__=="__main__":
    r=summarize();a.output(HERE/"cost_receipt.json",r);print({k:v for k,v in r.items() if k!="pipeline_job_costs"})
