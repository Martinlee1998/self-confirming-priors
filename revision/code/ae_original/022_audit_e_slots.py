"""Offline linkage and exact historical parser check for all 12 E slots."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def prompt_digest(s):
    return 'sha256:' + hashlib.sha256(s.encode('utf8')).hexdigest()


def verify(root, historical):
    sys.path.insert(0, str(historical))
    from parse_validate_graph_prior_output_v1 import validate_prior
    from historical_extract import extract_json_text, leakage_hits

    plan = read(root/'request_plan.json')
    analysis = read(root/'analysis.json')
    locked = read(root/'evaluation_lock.json')
    schema = read(historical/'alpagd_graph_prior_schema_v1.json')
    source = read(historical/'crafter_achievements_v1.json')
    assert plan['planned_slots'] == analysis['planned_slots'] == 12 and analysis['complete']
    assert plan['slots_per_model'] == 6 and not plan['retry_failed_or_invalid_slots']
    assert locked['original_twelve_slot_plan_sha256'] == hashlib.sha256((root/'request_plan.json').read_bytes()).hexdigest()
    rows = analysis['slots']
    order = [(m, n, str(n) if m == 'deepseek-flash' else f'pro_{n}') for m,n in plan['dispatch_order']]
    assert {m for m,_,_ in order} == {'deepseek-flash','deepseek-v4-pro'}
    assert [tag for _,_,tag in order] == [r['id'] for r in rows]
    for path in ('dispatched','messages'):
        assert {p.stem for p in (root/path).glob('*.json')} == {tag for _,_,tag in order}
    for model, spec in plan['models'].items():
        assert spec['body']['model'] == model
        text, = [x['content'] for x in spec['body']['messages'] if x['role']=='user']
        assert prompt_digest(text)==spec['rendered_prompt_hash']
        binding=spec['expected_output_prompt_hash']
        assert text.count(binding)==1
        assert prompt_digest(text.replace(binding,'sha256:TO_BE_FILLED_BY_CAPTURE_SCRIPT'))==binding
    verified=[]
    for (m,n,tag),row in zip(order,rows):
        q=read(root/'dispatched'/f'{tag}.json')
        r=read(root/'messages'/f'{tag}.json')
        for k in ('slot','requested_model','started_utc','expected_output_prompt_hash','rendered_prompt_hash'):
            assert q[k] == r[k],(tag,k)
        assert r['slot']==n and r['requested_model']==m==row['requested_model']
        assert r['status']==row['status'] and r.get('finish_reason')==row['finish_reason']
        assert all(r[k]==plan['models'][m][k] for k in ('expected_output_prompt_hash','rendered_prompt_hash'))
        assert r['status']=='returned' and r['finish_reason']=='stop'
        content=r['content']
        value=json.loads(extract_json_text(content))
        issues=validate_prior(value,schema,source)
        leakage=leakage_hits(content)
        assert issues==row['diagnostics']['g7_errors']
        assert len(leakage)==row['diagnostics']['output_leakage_pattern_count']
        assert hashlib.sha256(content.encode()).hexdigest()==row['diagnostics']['content_sha256']
        eligible=not issues and not leakage
        assert eligible==row['eligible']
        if eligible:
            assert read(root/'parsed'/f'{tag}.json')==value==row['parsed_prior']
        else:
            assert not (root/'parsed'/f'{tag}.json').exists()
        verified.append(dict(id=tag,requested_model=m,eligible=eligible,parser_errors=issues))
    assert {p.stem for p in (root/'parsed').glob('*.json')}=={r['id'] for r in verified if r['eligible']}
    assert [r['id'] for r in verified if r['eligible']]==locked['fixed_proposal_slots']
    assert sum(r['eligible'] for r in verified)==9
    contract=read(root/'formal'/'contract.json')
    assert {p.stem:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'parsed').glob('*.json')}==contract['proposal_sha256']
    return dict(verified=True,received=12,eligible=9,ineligible=3,slots=verified)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cohort', type=Path, default=ROOT/'api_validation')
    p.add_argument('--historical', type=Path, default=ROOT/'dependencies'/'historical_parser')
    a=p.parse_args()
    print(json.dumps(verify(a.cohort,a.historical),indent=2,allow_nan=False))
