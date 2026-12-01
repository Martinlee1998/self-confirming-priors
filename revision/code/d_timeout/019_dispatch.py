"""Execute six approved fixed-policy D shards and audit each before declaring completion."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
ACTORS=(2026081911,2026081912,2026081913,2026081914,29001101,29001102)

def j(p):return json.loads(p.read_text('utf8'))
def write(p,obj):
    with p.open('x',encoding='utf8') as f:json.dump(obj,f,indent=2,allow_nan=False)
def clock():return datetime.now(timezone.utc).isoformat()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=3);ap.add_argument('--eval-width',type=int,default=8)
    v=ap.parse_args();aff=sorted(os.sched_getaffinity(0))
    assert 1<=v.workers<=len(aff) and j(ROOT/'kat/passed.json')['passed']
    bank=j(ROOT/'formal/bank.json');assert sum(len(r['eligible']) for r in bank)==280
    gpu_used=int(subprocess.check_output(['/usr/lib/wsl/lib/nvidia-smi','--query-gpu=memory.used',
        '--format=csv,noheader,nounits'],text=True,timeout=6).strip())
    if gpu_used>13500:raise RuntimeError(f'GPU used {gpu_used} MiB: resource coordinator requires waiting')
    write(ROOT/'formal_dispatch.json',dict(utc=clock(),pid=os.getpid(),cpus=aff,workers=v.workers,eval_width=v.eval_width,
        gpu_used_mib_before_launch=gpu_used,actors=ACTORS,physical=13440,phase='after scalar KAT and prepolicy admission'))
    t=time.monotonic()
    for actor in ACTORS:
        log=ROOT/f'formal_{actor}.log'
        print(json.dumps(dict(event='start',actor=actor,time=clock())),flush=True)
        with log.open('x',buffering=1) as f:
            subprocess.run([sys.executable,'-u','launch.py','formal','--actor',str(actor),'--workers',str(v.workers),
                            '--eval-width',str(v.eval_width),'--alloc','.15'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
        subprocess.run([sys.executable,'audit.py','formal','--actors',str(actor),'--out',f'ledger_{actor}.json'],
                       cwd=ROOT,check=True)
        print(json.dumps(dict(event='actor_passed',actor=actor,time=clock())),flush=True)
    subprocess.run([sys.executable,'audit.py','formal','--out','audited_results.json'],cwd=ROOT,check=True)
    result=j(ROOT/'audited_results.json')
    write(ROOT/'formal_complete.json',dict(utc=clock(),wall=time.monotonic()-t,physical=result['physical'],actions=result['actions']))

if __name__=='__main__':main()
