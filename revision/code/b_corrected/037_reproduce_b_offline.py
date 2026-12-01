"""Recompute unchanged B reductions in a fresh directory; no experiment code.

--outputs JSON maps the fifteen keys below to exact staged reference members.
The first-request ledgers are compared as decoded records, not gzip timestamps.
Run against a fresh extracted candidate; this alone does not authorize release.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import shutil
import uuid

KEYS = ('original_summary','continued_summary','original_compact','continued_compact',
        'original_first_divergence','continued_first_divergence',
        'original_ledger','continued_ledger','parent_child','whole_reporting_grid',
        'independent','coupling','script_equality','comparison','summary_independent')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',type=Path)
    p.add_argument('--outputs',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--receipt',type=Path,required=True)
    a=p.parse_args()
    root=a.stage.resolve(); cap=root/'experiments/capacity'
    references=json.loads(a.outputs.read_text())
    assert set(references)==set(KEYS)
    assert not a.work.exists() and not a.receipt.exists()
    a.work.mkdir(parents=True,exist_ok=False)
    out={}
    for key,name in references.items():
        ref=(root/name).resolve()
        assert ref.is_relative_to(root) and ref.is_file()
        out[key]=a.work/ref.name
    assert len(set(out.values()))==15
    def run(script,*args):
        subprocess.run([sys.executable,'-B',str(cap/script),*map(str,args)],check=True)
    for prefix,continued in [('original',False),('continued',True)]:
        flag=['--continued'] if continued else []
        run('reduce.py',cap,'--out',out[prefix+'_summary'],*flag)
        run('compact.py',out[prefix+'_summary'],'--out',out[prefix+'_compact'])
        run('first_divergence.py',cap,'--ledger',out[prefix+'_ledger'],
            '--summary',out[prefix+'_first_divergence'],*flag)
    run('parent_child.py',root/'experiments','--out',out['parent_child'])
    for name in ('dev_results.json','dev40_results.json','c_results.json'):
        shutil.copyfile(cap/'results'/name,a.work/name)
    run('interpretation_grid.py',a.work,'--out',out['whole_reporting_grid'])
    def verify(script,*args):
        subprocess.run([sys.executable,'-B',str(root/'verification'/script),*map(str,args)],check=True)
    verify('audit_capacity_graphs.py',cap,'--mean-dir',
           root/'runtime/project/results/alpagd_g7_prompt_schema_repair_capture_v1/parsed_outputs',
           '--pro2',root/'runtime/priors/pro_2.json','--require-all','--continued','--out',out['independent'])
    verify('audit_capacity_coupling.py',cap,'--expected-episodes','39424','--out',out['coupling'])
    verify('compare_B_control.py','--original-formal',root/'original_reference',
           '--corrected-formal',cap,'--original-audit',root/'verification/B_independent_final.json',
           '--corrected-audit',out['independent'],'--coupling',out['coupling'],
           '--script-out',out['script_equality'],'--out',out['comparison'])
    verify('describe_B_complete.py','--audit',out['independent'],
           '--grid',out['whole_reporting_grid'],'--out',out['summary_independent'])
    results={}
    for key,path in out.items():
        ref=root/references[key]
        if key.endswith('_ledger'):
            with gzip.open(path,'rt') as x,gzip.open(ref,'rt') as y:
                from itertools import zip_longest
                assert all(json.loads(i)==json.loads(j) for i,j in zip_longest(x,y,fillvalue='null'))
        else:
            assert json.loads(path.read_text())==json.loads(ref.read_text()),key
        results[key]=dict(reference=references[key],reference_sha256=sha(ref),recomputed_sha256=sha(path),equal=True)
    # Bind every raw/snapshot/start/completion, scientific reducer, prior and
    # selected historical dependency used. No checkpoint/teacher input is read.
    paths=set(cap.glob('*.py'))|set((cap/'graph').rglob('*'))
    paths |= set((root/'experiments/request_timing/dev').rglob('*'))
    paths |= set((root/'original_reference').rglob('*'))
    paths |= set((root/'runtime/priors').rglob('*.json'))
    paths |= set((root/'runtime/project/results').rglob('*.json'))
    paths |= set((root/'verification').glob('*.py'))
    paths |= {root/'verification/B_independent_final.json'}
    paths |= {cap/'results'/name for name in ('dev_results.json','dev40_results.json','c_results.json')}
    paths |= set(root/name for name in references.values())
    if a.outputs.resolve().is_relative_to(root):
        paths.add(a.outputs.resolve())
    bindings={path.relative_to(root).as_posix():sha(path) for path in sorted(paths) if path.is_file()}
    closure_path=root/'numerical_control/complete.json'
    closure=json.loads(closure_path.read_text())
    assert closure['accepted_complete'] is True
    assert not closure['failed'] and not closure['not_started'] and closure['stop_reason'] is None
    registration=json.loads((root/'numerical_control/registration.json').read_text())['manifest']
    jobs={j['id']:j for j in registration['jobs']}
    if closure.get('schema')=='B-fixed-width-fenced-overlap-closure-v1':
        adopted,resumed=closure['adopted'],closure['resumed']
        assert not set(adopted)&set(resumed) and set(adopted)|set(resumed)==set(jobs)
        old=json.loads((root/'numerical_control/original_fenced_closure.json').read_text())
        assert old['accepted_complete'] is False and set(old['closed'])==set(adopted)
        assert set(old['not_started'])==set(resumed)
        provenance=json.loads((root/'STAGING_PROVENANCE.json').read_text())
        original_hashes={e['destination']:e['source_sha256'] for e in provenance['files']}
        for records,origin in [(adopted,'old'),(resumed,'overlap')]:
            for key,r in records.items():
                j=jobs[key];base='experiments/capacity/'+j['path']+'/'
                assert r['job']==j and r['origin']==origin
                assert bindings[base+'rows.jsonl.gz']==r['raw_sha256']
                assert bindings[base+'frozen_graphs.json']==r['frozen_sha256']
                assert original_hashes[base+'complete.json']==r['complete_sha256']
        assert closure['rows']=={'acquisition':11264,'evaluation':28160}
        assert provenance['physical_closure']['original_accepted_complete'] is False
        bindings['numerical_control/original_fenced_closure.json']=sha(root/'numerical_control/original_fenced_closure.json')
    else:
        assert len(closure['closed'])==28 and set(closure['closed'])==set(jobs)
    bindings['numerical_control/complete.json']=sha(closure_path)
    bindings['numerical_control/registration.json']=sha(root/'numerical_control/registration.json')
    receipt=dict(verified=True,policy_executions=0,recomputed_outputs_match=True,
                 outputs=results,input_sha256=bindings,offline_instance_id=str(uuid.uuid4()),
                 native_full_census_recomputed=True,coupling_recomputed=True,
                 original_script_equality_recomputed=True,reporting_grid_reconstructed=True)
    with a.receipt.open('x',encoding='utf8') as f:json.dump(receipt,f,indent=2);f.write('\n')
    print('Fifteen full offline B reductions/audits match; no policy executions.')


if __name__=='__main__':main()
