"""Third, prospectively added all-active-witness condition; same trial engine/banks."""
import os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"native_types"))
import panel as p
import torch
if __name__=="__main__":
    fit=int(sys.argv[1]);assert fit in p.FIT
    os.sched_setaffinity(0,{4,5} if fit==p.FIT[0] else {10,11})
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.cuda.set_per_process_memory_fraction(.12)
    p.HERE=HERE
    t=p.Trial("complex_witness",fit)
    t.inputs["witness_runner"]=p.e.sha(Path(__file__))
    chains=[(case,s,p.scaffold(case)) for case in p.SCENARIOS for s in range(2)]
    for k in range(32):
        t.run([(case,(41310000+100*s+k,s,"N_witness",k+1,g,{},"acquisition")) for case,s,g in chains])
        if k%4==0: print("witness acquisition",k+1,flush=True)
    for s in range(2):
        t.eval([(c,s,"N_witness",g) for c,s1,g in chains if s==s1],p.COMPLEX_EVAL,8)
    t.finish()
