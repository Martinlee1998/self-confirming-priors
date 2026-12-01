"""Shared original-update guard; never changes optimizer/sample arithmetic."""
import json,os,time
from pathlib import Path

def priority_proof(root):
    import hashlib
    root=Path(root);proof=json.loads((root/'priority_smoke.json').read_text())
    if not proof['passed'] or proof['override_file_sha256']!=hashlib.sha256((root/'priority_overrides.py').read_bytes()).hexdigest():
        raise RuntimeError('Original passing priority smoke/source binding required')

def save(path,row):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(row,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def fatal(lock,error):
    try:save(Path(lock).with_suffix('.failure.json'),{'failed':True,'pid':os.getpid(),'error':str(error),'time':time.time()})
    finally:
        try:
            import multiprocessing
            for child in multiprocessing.active_children():
                try:child.terminate()
                except (OSError,ValueError):pass
        finally:os._exit(86)

def guard(original,torch,lock,phases):
    import fcntl
    lock=Path(lock);lock.parent.mkdir(parents=True,exist_ok=True)
    def update(*args,**kwargs):
        try:
            torch.cuda.synchronize();torch.cuda.empty_cache();waiting=time.perf_counter()
            with lock.open('a+') as handle:
                fcntl.flock(handle,fcntl.LOCK_EX);acquired=time.perf_counter()
                if lock.with_suffix('.failure.json').exists():os._exit(85)
                try:
                    result=original(*args,**kwargs)
                    if result[0]!=32:raise RuntimeError('Original update did not execute32microsteps')
                    torch.cuda.synchronize();torch.cuda.empty_cache()
                except BaseException as exc:fatal(lock,exc) # Exit while lock held; no retained traceback tensors.
                phases.append({'phase':'update','wait_seconds':acquired-waiting,'seconds':time.perf_counter()-acquired})
                fcntl.flock(handle,fcntl.LOCK_UN)
            return result
        except BaseException as exc:fatal(lock,exc)
    return update
