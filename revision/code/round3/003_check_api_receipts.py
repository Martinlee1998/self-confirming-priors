"""Read-only admission check for the six new archived API slots; no client or network calls."""
import json
from pathlib import Path
BASE=Path(__file__).resolve().parent.parent/"api_cohort"
def read(p):return json.loads(p.read_text(encoding="utf8"))
def verify():
    plan=read(BASE/"request_plan.json");report=read(BASE/"analysis.json")
    assert plan["planned_slots"]==6 and plan["slots_per_model"]==3 and not plan["retry_failed_or_invalid_slots"]
    assert report["complete"] and len(report["slots"])==6
    expected={"1","2","3","pro_1","pro_2","pro_3"}
    assert {s["id"] for s in report["slots"]}==expected
    for sub in ("dispatched","messages","parsed"):
        assert {x.stem for x in (BASE/sub).glob("*.json")}==expected
    for x in report["slots"]:
        f=x["id"]+".json";returned=read(BASE/"messages"/f);receipt=read(BASE/"dispatched"/f);parsed=read(BASE/"parsed"/f)
        model=x["requested_model"]
        for k in ("expected_output_prompt_hash","rendered_prompt_hash"):
            assert receipt[k]==returned[k]==plan["models"][model][k]
        assert receipt["requested_model"]==returned["requested_model"]==model
        assert x["eligible"] and x["status"]==returned["status"]=="returned" and returned["finish_reason"]==x["finish_reason"]=="stop"
        assert x["diagnostics"]["g7_schema_valid"] and not x["diagnostics"]["output_leakage_pattern_count"]
        assert json.loads(returned["content"])==x["parsed_prior"]==parsed
        print(x["id"],model,"eligible",len(parsed["edge_priors"]),"listed edges")
if __name__=="__main__":verify()
