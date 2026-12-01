"""Bounded new sampling, independent of the historical experiment folders."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from urllib.error import HTTPError
from urllib.request import Request, build_opener, HTTPRedirectHandler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "experiments/alpagd_rl/scripts"))
import run_g7_prompt_schema_repair_capture_v1 as old
g = old.g6
FLASH, PRO = "deepseek-flash", "deepseek-v4-pro"
URL = "https://api.deepseek.com/chat/completions"
SYSTEM = "Return JSON only. Provide a fallible achievement dependency graph prior, not final graph truth."

def utc():
    return datetime.now(timezone.utc).isoformat()

def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)

def prepare():
    manual = g.MANUAL_CONTEXT_PATH.read_text(encoding="utf-8")
    nodes = json.dumps(g.load_json(g.ACHIEVEMENTS_PATH)["achievement_ids"], ensure_ascii=False, indent=2)
    original, old_inner, old_rendered = old.render_repair_prompt(manual, nodes)
    historic = g.load_json(old.COMPLETIONS_PATH)
    assert len(historic) == 3 and all(r["rendered_prompt_hash"] == old_rendered for r in historic)
    base = old.PROMPT_PATH.read_text(encoding="utf-8").replace("{{MANUAL_CONTEXT}}",manual).replace("{{ACHIEVEMENT_ID_ENUM_JSON}}",nodes)
    assert base.count(PRO) == 1
    items = {}
    cost = 0.0
    for model, input_rate, output_rate in [(FLASH,.3,1.2),(PRO,1.32,3.96)]:
        text = base.replace(PRO, model)
        inner = g.sha256_text(text)
        prompt = text.replace("sha256:TO_BE_FILLED_BY_CAPTURE_SCRIPT", inner)
        assert not g.leakage_hits(prompt) and (model != PRO or prompt == original)
        body = dict(model=model, messages=[dict(role="system",content=SYSTEM),dict(role="user",content=prompt)],
                    thinking={"type":"enabled"},reasoning_effort="high",stream=False,
                    max_tokens=32768,response_format={"type":"json_object"})
        # Conservative preflight: count every input byte as a token plus framing.
        cost += 3*((len((SYSTEM+prompt).encode())+256)*input_rate + 32768*output_rate)/1e6
        items[model] = (body,inner,g.sha256_text(prompt))
    assert cost < 1.0
    return items, cost

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None

def capture(job, items, key):
    model, ix = job
    tag = str(ix) if model == FLASH else "pro_"+str(ix)
    dest = HERE/"messages"/(tag+".json")
    lock = HERE/"dispatched"/(tag+".json")
    if dest.exists() or lock.exists():
        return
    body,inner,rendered_hash = items[model]
    started = utc()
    row = dict(slot=ix,requested_model=model,started_utc=started,
               expected_output_prompt_hash=inner,rendered_prompt_hash=rendered_hash)
    lock.parent.mkdir(exist_ok=True)
    with lock.open("x",encoding="utf-8") as f:
        json.dump(row,f)
    req = Request(URL,data=json.dumps(body).encode(),headers={"Content-Type":"application/json","Authorization":"Bearer "+key},method="POST")
    try:
        with build_opener(NoRedirect()).open(req,timeout=900) as response:
            raw = json.loads(response.read())
        ch = raw["choices"][0]
        content = ch["message"].get("content") or ""
        row.update(status="returned",model=raw.get("model"),response_id=raw.get("id"),server_created=raw.get("created"),
                   finish_reason=ch.get("finish_reason"),usage=raw.get("usage"),content=content)
    except HTTPError as err:
        row.update(status="http_error",http_status=err.code)
    except Exception as err:
        row.update(status="unreturned",exception_class=type(err).__name__)
    row["ended_utc"] = utc()
    save(dest,row)
    print(tag,row["status"],row.get("finish_reason"),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",action="store_true")
    args=p.parse_args()
    items,cost=prepare()
    save(HERE/"request_plan.json",dict(planned_slots=6,max_combined_usd_at_peak=round(cost,5),
         models={k:{"body":v[0],"expected_output_prompt_hash":v[1],"rendered_prompt_hash":v[2]} for k,v in items.items()}))
    if args.run:
        key=os.environ.get("DEEPSEEK_API_KEY") or g.read_key()
        jobs=[(m,i) for i in (1,2,3) for m in (FLASH,PRO)]
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda j:capture(j,items,key),jobs))
    else:
        print("Historical prompt matched; six slots; peak upper bound USD",round(cost,3))
