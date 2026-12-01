"""Portable optional compact/cache launcher; one complete registered neural job only."""
import argparse,ast,collections,copy,importlib.util,json,runpy,sys
from pathlib import Path
import numpy as np
from teacher import HERE
import eval_selector22 as e

def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
    p=argparse.ArgumentParser();p.add_argument('--check-only',action='store_true');p.add_argument('job',choices=('B','C','C-sync'));p.add_argument('args',nargs=argparse.REMAINDER);a=p.parse_args();impl=HERE/'implementation';k=load('released_active_lanes',impl/'active_batch_v2.py');src=impl/'reset_cache.py';defs=[n for n in ast.parse(src.read_text()).body if isinstance(n,ast.ClassDef)and n.name in ('Clone','ResetCache')];assert len(defs)==2
    ns={'OrderedDict':collections.OrderedDict,'deepcopy':copy.deepcopy,'np':np,'ORIGINAL':e.StableEnv};exec(compile(ast.Module(body=defs,type_ignores=[]),str(src),'exec'),ns);cache=ns['ResetCache'](192)
    proof=json.loads((impl/'kat32.json').read_text());assert proof['all_exact'] and proof['exact']==proof['total']==352
    if a.job=='C-sync':
        sys.path.insert(0,str(impl));from c_sync import CSyncPool
        check=json.loads((impl/'c_sync_KAT.json').read_text());assert check['deployment_gate_passed']and check['exact_v2_forward_bank_complete'];c=load('released_timing_sync',HERE.parent/'request_timing/run.py');pool=CSyncPool(c)
        try:
            if a.check_only:print('Public C synchronized CPU pool initialized and closed; no model query.');return
            assert len(a.args)>=2 and a.args[0]in ('dev','timing')and a.args[1]!='script'and '--batch'in a.args and a.args[a.args.index('--batch')+1]=='32';c.neural=lambda model,specs:pool.run_requests(model,specs)[0];sys.argv=[str(HERE.parent/'request_timing/run.py'),*a.args];c.main()
        finally:pool.close()
        return
    if a.check_only:
        env=cache(42008091);rgb=env.reset();env2=cache(42008091);rgb2=env2.reset();assert np.array_equal(rgb,rgb2)and e.reset_fingerprint(env,rgb)==e.reset_fingerprint(env2,rgb2);print('Portable compact and clean-reset kernels loaded; no policy query or CUDA initialization.');return
    assert len(a.args)>=2 and 'script'not in a.args[:2] and '--batch'in a.args and a.args[a.args.index('--batch')+1]=='32';csrc=HERE.parent/'request_timing/run.py';oldenv=e.StableEnv;oldrun=e.run_batch;e.StableEnv=cache
    try:
        if a.job=='B':
            assert '--stream'not in a.args;src=HERE/'graph_panel.py';e.run_batch=lambda model,specs,soft,device='cuda':k.graph_batch(e,model,specs,soft,device=device)[0];sys.argv=[str(src),*a.args];runpy.run_path(str(src),run_name='__main__')
        else:
            assert a.args[0]in ('dev','timing');c=load('released_timing',csrc);c.neural=lambda model,specs:k.request_batch(c,model,specs)[0];sys.argv=[str(csrc),*a.args];c.main()
    finally:e.StableEnv=oldenv;e.run_batch=oldrun

if __name__=='__main__':main()
