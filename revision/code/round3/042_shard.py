"""Independent, same-protocol controller shard with verified no-clobber handoff."""
from datetime import datetime, timezone
import argparse
import ctypes
import json
import os
from pathlib import Path
import time
import run
import reduce


def publish(src, dest):
    # Linux renameat2 RENAME_NOREPLACE: an existing primary path cannot be
    # overwritten (not even an empty one), and the complete tree arrives at once.
    api=ctypes.CDLL(None,use_errno=True)
    at_fdcwd=-100
    ret=api.renameat2(at_fdcwd,os.fsencode(src),at_fdcwd,os.fsencode(dest),1)
    if ret:
        err=ctypes.get_errno()
        raise OSError(err,os.strerror(err),str(dest))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--controller',type=int,choices=run.CONTROLLERS,required=True)
    args=parser.parse_args()
    controller=args.controller
    root=args.root
    formal=root/'formal'
    staged=root/f'production_shard_{controller}'
    destination=formal/str(controller)
    assert not destination.exists() and (root/'session.lock').is_file()
    staged.mkdir()
    assert run.read(root/'smoke_check.json')['verified']
    run.torch.set_num_threads(1)
    run.torch.set_num_interop_threads(1)
    run.ensure_sources()
    primary=run.read(formal/'provenance.json')
    assert primary['schema']==run.SCHEMA and primary['torch']==run.torch.__version__
    assert run.sha(run.__file__)==next(x for k,x in primary['sources'].items() if k.endswith('/run.py'))
    assert run.sha(run.HERE/'PROTOCOL.md')==primary['sources'][str(run.HERE/'PROTOCOL.md')]
    bank=run.read(formal/'native_bank.json')
    t=time.monotonic()
    start=datetime.now(timezone.utc).isoformat()
    print(json.dumps(dict(event='shard_begin',controller=controller,utc=start,
                          cores=sorted(os.sched_getaffinity(0)),workers=10)),flush=True)
    pool=run.Pool(10)
    try:
        run.run(staged,bank,pool,(controller,),False)
    finally:
        pool.close()
    grid=reduce.check_bank(formal,False)
    chains=[reduce.chain_result(staged,grid,controller,p,s) for p,s in run.CONTEXTS]
    actions=sum(a['actions'] for c in chains for k in ('acquisition','evaluation') for a in c[k].values())
    time_rows=[run.read(f) for f in (staged/str(controller)/'timing').glob('*.json')]
    assert actions==sum(row['environment_actions'] for row in time_rows)
    receipt=dict(event='shard_verified',controller=controller,utc=datetime.now(timezone.utc).isoformat(),
                 start_utc=start,wall=time.monotonic()-t,environment_actions=actions,batches=len(time_rows),
                 cores=sorted(os.sched_getaffinity(0)),workers=10,
                 source='same run.run implementation, acquisition and evaluation common-bank validation',
                 publication='renameat2 NOREPLACE complete tree')
    run.save(staged/str(controller)/'shard_receipt.json',receipt)
    publish(staged/str(controller),destination)
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    main()
