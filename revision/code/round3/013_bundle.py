"""Package verified, allowlisted matched-comparator evidence; never weights."""
from collections import Counter
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile

import reduce

PUBLIC_OMIT = {
    'telemetry.jsonl','formal.log','scheduler.log','smoke.log','reference_smoke.log','schedule.py','progress.py',
    'shard_2026081913.log','shard_2026081914.log','shard_c3_affinity.log',
    'launch_attempt_path_spelling/formal.log','launch_attempt_path_spelling/telemetry.jsonl'
}
AUDIT_TIMING_ONLY = {
    'environment_actions','batches','batch_seconds_sum','batch_setup_seconds_sum'
}


def public_bytes(f, root):
    raw=f.read_bytes()
    data=raw.replace(str(root).encode()+b'/',b'')
    archive=re.compile(rb'/home/[^/\s]+/experiments(?=/|[\047\042])')
    checkpoint=re.compile(rb'/home/[^/\s]+/experiments/pc3_v10_real_20260820(?=/artifacts/)')
    data=checkpoint.sub(b'@CHECKPOINT_ROOT@',data)
    data=archive.sub(b'@RUNTIME_SOURCE@',data)
    data=re.sub(rb'/home/[A-Za-z0-9._-]+(?=/)',b'@LOCAL_HOME@',data)
    if f.name in ('results.json','smoke_check.json'):
        obj=json.loads(data)
        obj['timings']={k:v for k,v in obj['timings'].items() if k in AUDIT_TIMING_ONLY}
        data=json.dumps(obj,indent=2,sort_keys=True,allow_nan=False).encode()
    if f.name in ('provenance.json','shard_receipt.json') or f.parent.name=='timing':
        obj=json.loads(data)
        for k in ('cores','cuda_peak_allocated','utc','start_utc','runner_pid'):
            obj.pop(k,None)
        data=json.dumps(obj,sort_keys=True,allow_nan=False).encode()
    assert not re.search(rb'(?:sk-[A-Za-z0-9_-]{24,}|gh[pousr]_[A-Za-z0-9]{32,}|AKIA[A-Z0-9]{16})',data),f.name
    assert not re.search(rb'/home/[A-Za-z0-9._-]+/',data),f.name
    return raw,data


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--public',action='store_true')
    a=parser.parse_args()
    root=a.root.resolve()
    out=a.out.resolve()
    result=reduce.j(root/'results.json')
    assert result['verified'] and not result['smoke'] and result['chain_count']==16
    assert reduce.j(root/'formal/passed.json')=={'status':'COMPLETE','smoke':False}
    assert not out.exists()
    fixed = ['README.md','PROTOCOL.md','run.py','checks.py','reduce.py','schedule.py','shard.py','progress.py','runtime_support.py',
             'bundle.py','smoke.log','smoke_check.json','formal.log','formal_admission.log','telemetry.jsonl',
             'scheduler.log','results.json','formal/provenance.json','formal/native_bank.json','formal/passed.json']
    optional = ['reference_smoke.log','shard_2026081913.log','shard_2026081914.log','shard_c3_affinity.log',
                'launch_attempt_path_spelling/formal.log','launch_attempt_path_spelling/telemetry.jsonl']
    if a.public:
        fixed=[p for p in fixed if p not in PUBLIC_OMIT]
        optional=[p for p in optional if p not in PUBLIC_OMIT]
    paths=[root/p for p in fixed]+[root/p for p in optional if (root/p).exists()]
    runtime=root/'runtime_source'
    rmanifest=reduce.j(runtime/'RUNTIME_MANIFEST.json')
    paths+=[runtime/'RUNTIME_MANIFEST.json',*[runtime/p for p in rmanifest['sources']]]
    grid=reduce.check_bank(root/'formal',False)
    counts=Counter()
    for c in reduce.CONTROLLERS:
        controller=root/'formal'/str(c)
        paths+=[controller/'model.json',controller/'complete.json']
        if (controller/'shard_receipt.json').exists():
            paths.append(controller/'shard_receipt.json')
        for p in reduce.PRIORS:
            for s in reduce.STREAMS:
                folder=controller/f'{p}_{s}'
                paths.append(folder/'freeze.json')
                for phase in ('acq','eval'):
                    for e in grid[p,s,phase]['eligible']:
                        paths.append(folder/f'{phase}_{e["world"]}.json')
                        counts[phase]+=1
        paths+=sorted((controller/'timing').glob('*.json'))
    assert counts=={'acq':640,'eval':1600}
    assert len(paths)==len(set(paths)) and all(f.is_file() and not f.is_symlink() and root in f.resolve().parents for f in paths)
    assert all(f.suffix in ('.json','.jsonl','.py','.md','.log') for f in paths)
    manifest=dict(files=len(paths),record_counts=counts,native_worlds=sum(len(v['eligible']) for v in grid.values()),
                  portable_public_copy=a.public,
                  contents='source, logs, native bank, audit and effects; no checkpoint bytes, provider payloads, credentials or caches',
                  run_sources_hash_note='Execution and runtime provenance record original bytes before path mapping. '
                                        'Path-normalized files have both mapped and source digests in this manifest.')
    tmp=out.with_suffix(out.suffix+'.part')
    assert not tmp.exists()
    with tarfile.open(tmp,'x:gz',compresslevel=3) as tar:
        mapped={}
        for f in sorted(paths):
            name=f.relative_to(root).as_posix()
            if not a.public:
                tar.add(f,arcname=name,recursive=False)
                continue
            raw,data=public_bytes(f,root)
            if raw!=data:
                mapped[name]={'source_sha256':hashlib.sha256(raw).hexdigest(),
                              'mapped_sha256':hashlib.sha256(data).hexdigest()}
            member=tarfile.TarInfo(name)
            member.size=len(data)
            tar.addfile(member,io.BytesIO(data))
        if mapped:
            manifest['public_normalizations']=mapped
        if a.public:
            manifest['withheld_for_public_copy']='host/device telemetry, absolute install paths, core affinity and machine resource readings'
        data=json.dumps(manifest,indent=2,sort_keys=True).encode()
        item=tarfile.TarInfo('BUNDLE_MANIFEST.json')
        item.size=len(data)
        tar.addfile(item,io.BytesIO(data))
    tmp.rename(out)
    print(json.dumps({**manifest,'archive':str(out),'bytes':out.stat().st_size},sort_keys=True))


if __name__=='__main__':
    main()
