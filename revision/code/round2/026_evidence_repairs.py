"""Offline, direction-preserving audit and narrowly allowlisted raw supplement."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXT = ROOT / 'revision_neucom_20261118_extension'
RAW = ROOT / 'revision_neucom_20261117/experiments/es_seeds/r2_cpu/historical_16chains_raw_evidence/pc3_v15_p1_evidence_seeking_20260828/artifacts/acquisition'

# Path-only Windows long-path relocation; numerical audit unchanged.
import sys
if sys.platform == 'win32': RAW = Path('\\\\?\\' + str(RAW.resolve()))

def load(p):
    return json.loads(p.read_text(encoding='utf-8'))

def counts(arm, offer):
    steps = arm['first_hit_steps']
    a, b = offer['pair']
    ta, tb = steps[a], steps[b]
    strict = ta is not None and tb is not None and ta < tb
    return Counter(offers=1, either=int(ta is not None or tb is not None),
                   strict_A_before_B=int(steps['A'] is not None and steps['B'] is not None and steps['A'] < steps['B']),
                   strict_B_before_A=int(steps['A'] is not None and steps['B'] is not None and steps['B'] < steps['A']),
                   credited_probe_before_blocker=int(strict))

def validate_full20(reference, candidate):
    """Twenty directed Boolean decisions, not ten selected edges."""
    assert set(reference) == set(candidate) and len(reference) == 20
    assert all(type(x) is bool for x in [*reference.values(), *candidate.values()])
    assert sum(reference.values()) == 10
    return dict(decisions=20, active=10, inactive=10,
                matching=sum(reference[k] == candidate[k] for k in reference),
                full_match=reference == candidate)

def audit():
    grouped = defaultdict(Counter)
    files = sorted(RAW.rglob('*.json'))
    assert len(files) == 320
    for path in files:
        row = load(path)
        controller, stream, _ = row['identity']
        arm = row['arms']['ES']
        for offer in arm['es_challenges']:
            if offer['pair_key'] != 'A|B':
                continue
            assert offer['pair'] in (['A', 'B'], ['B', 'A'])
            assert [offer['probe_target'], offer['blocker']] == offer['pair']
            c = counts(arm, offer)
            assert bool(c['credited_probe_before_blocker']) == arm['es_pair_evidence']['A|B']
            direction = 'forward' if offer['pair'] == ['A', 'B'] else 'reverse'
            for key in ((str(controller), str(stream), direction), ('all', 'all', direction), ('all', 'all', 'both')):
                grouped[key].update(c)
    result = {'raw_files': len(files), 'rows': [dict(controller=k[0], stream=k[1], direction=k[2], **v) for k,v in sorted(grouped.items())]}
    totals = {r['direction']: r for r in result['rows'] if r['controller'] == 'all'}
    for direction, expected in [('forward',(156,155,8)), ('reverse',(18,11,0)), ('both',(174,166,8))]:
        assert tuple(totals[direction][k] for k in ('offers','either','credited_probe_before_blocker')) == expected
    assert totals['reverse']['strict_A_before_B'] == 10
    return result

def supplemental():
    proposals = EXT/'experiments/deepseek_flash/analysis/proposals.json'
    plan = EXT/'experiments/deepseek_flash/request_plan.json'
    source_paths = {proposals, plan}
    refs = []
    for slot in load(proposals)['slots']:
        for item in slot.get('archived_inputs', []):
            p = ROOT/item['path']
            assert p.is_file(), item['path']
            source_paths.add(p)
            refs.append(dict(slot=slot['id'], original_reference=item['path'], archive_path=item['path']))
    # All input dependencies (including the local historical captures) are bundled;
    # no assertion that any unavailable remote completion was recovered.
    records = []
    members = {}
    forbidden = {'authorization','api_key','apikey','access_token','password'}
    def sanitize(obj):
        if isinstance(obj,dict):
            return {k:sanitize(v) for k,v in obj.items() if k.lower() not in forbidden}
        if isinstance(obj,list): return [sanitize(v) for v in obj]
        if isinstance(obj,str):
            return obj.replace('D:/Study_Files/Active Language-Prior','${PROJECT_ROOT}').replace('D:\\Study_Files\\Active Language-Prior','${PROJECT_ROOT}').replace('/opt/evidence/','${ORIGINAL_EXPERIMENTS_ROOT}/')
        return obj
    for p in sorted(source_paths):
        name = p.relative_to(ROOT).as_posix()
        original = p.read_bytes()
        payload = json.dumps(sanitize(json.loads(original)),ensure_ascii=False,indent=2).encode('utf-8')
        members[name] = payload
        records.append(dict(source_relative_path=name, archive_path=name, source_sha256=hashlib.sha256(original).hexdigest(), public_sha256=hashlib.sha256(payload).hexdigest(), size_bytes=len(payload)))
    # Verify exact rendered prompts and settings against every fresh slot receipt.
    models = load(plan)['models']
    for slot in load(proposals)['slots']:
        if slot['id'].startswith('historical_'): continue
        receipt = load(ROOT/slot['archived_inputs'][0]['path'])
        request = models[receipt['requested_model']]
        assert receipt['rendered_prompt_hash'] == request['rendered_prompt_hash']
        prompt = request['body']['messages'][1]['content']
        assert 'sha256:'+hashlib.sha256(prompt.encode()).hexdigest() == receipt['rendered_prompt_hash']
    assert all(r['archive_path'] in members for r in refs)
    manifest = dict(files=records, archived_input_resolution=refs, unresolved=[], fresh_raw_files=12,
                    prompt_and_settings_source=plan.relative_to(ROOT).as_posix(),
                    projection='Only transport credential keys and explicit local system-root strings redacted; scientific content and model identifiers preserved.')
    members['MANIFEST.json'] = json.dumps(manifest,indent=2).encode()
    with ZipFile(HERE/'raw_response_supplement_candidate.zip','w',ZIP_DEFLATED) as z:
        for name,payload in members.items(): z.writestr(name,payload)
    (HERE/'raw_response_supplement_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return manifest

if __name__ == '__main__':
    (HERE/'b7_direction_authoritative.json').write_text(json.dumps(audit(),indent=2),encoding='utf-8')
    m = supplemental()
    print(json.dumps(dict(raw_audit='PASS', supplement_files=len(m['files']), unresolved=m['unresolved'])))
