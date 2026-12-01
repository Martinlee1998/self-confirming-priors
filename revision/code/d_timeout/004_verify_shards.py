"""Verify the six downloadable D trajectory shards on a clean temporary extraction."""
import argparse
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

ACTORS=(2026081911,2026081912,2026081913,2026081914,29001101,29001102)
HERE=Path(__file__).resolve().parent

def unpack(archive,actor,tmp):
    stem=f'formal/{actor}/'; names=set(); arms=r'(P1|P2)_(401|402)'
    with tarfile.open(archive,'r:gz') as t:
        for m in t:
            name=m.name.rstrip('/')
            if m.isdir():
                assert name==stem[:-1] or re.fullmatch(re.escape(stem)+arms,name),name
                continue
            assert m.isreg() and name.startswith(stem) and name not in names,name
            tail=name[len(stem):]
            assert tail in {'complete.json','frozen.json','model.json'} or re.fullmatch(arms+r'/(acq|eval)_\d+\.json',tail),name
            dest=tmp.joinpath(*PurePosixPath(name).parts);dest.parent.mkdir(parents=True,exist_ok=True)
            with t.extractfile(m) as src, dest.open('xb') as out:shutil.copyfileobj(src,out)
            names.add(name)
    assert len(names)==563,(actor,len(names))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('shards',type=Path);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--summary',type=Path,required=True);v=ap.parse_args();s=v.shards.resolve()
    assert not v.out.exists() and not v.summary.exists()
    with tempfile.TemporaryDirectory(prefix='mend_d_verify_') as path:
        tmp=Path(path);(tmp/'formal').mkdir();shutil.copyfile(s/'admitted_bank.json',tmp/'formal/bank.json')
        for a in ACTORS:unpack(s/f'raw_{a}.tar.gz',a,tmp)
        rebuilt=tmp/'counts.json';summary=tmp/'summary.json'
        subprocess.run([sys.executable,'-B',str(HERE/'audit.py'),str(tmp/'formal'),'--out',str(rebuilt)],check=True)
        original=json.loads((s/'audited_results.json').read_text('utf8'));r=json.loads(rebuilt.read_text('utf8'))
        assert r==original
        subprocess.run([sys.executable,'-B',str(HERE/'summary.py'),str(rebuilt),str(summary)],check=True)
        sv=json.loads(summary.read_text('utf8')); assert len(sv['summary'])==12
        replay=[json.loads((s/f'replay_{a}.json').read_text('utf8')) for a in ACTORS]
        assert all(x['actors']==[a] and x['physics_replay_passed'] and x['physical_replays']==32 for a,x in zip(ACTORS,replay))
        result=dict(verified=True,actors=ACTORS,files_per_shard=563,physical=r['physical'],actions=r['actions'],
                    cells=len(r['cells']),online_ledger_exactly_reproduced=True,
                    sampled_physics_replays=sum(x['physical_replays'] for x in replay),
                    sampled_physics_replay_actions=sum(x['primitive_actions'] for x in replay))
        with v.out.open('x',encoding='utf8') as h:json.dump(result,h,indent=2)
        with v.summary.open('x',encoding='utf8') as h:json.dump(sv,h,indent=2,allow_nan=False)
        print(json.dumps(result))

if __name__=='__main__':main()
