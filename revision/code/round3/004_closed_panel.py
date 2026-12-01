"""Precommitted cross-model acquisition, using the same evaluator and public policy."""
import os,sys
from pathlib import Path
import panel as p
import torch
if __name__=="__main__":
    fit=int(sys.argv[1]);assert fit in p.FIT
    os.sched_setaffinity(0,{2,3} if fit==p.FIT[0] else {8,9})
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.cuda.set_per_process_memory_fraction(.12)
    t=p.Trial("closed",fit)
    t.inputs["closed_runner"]=p.e.sha(Path(__file__));t.inputs["closed_lock"]=p.e.sha(p.HERE/"CLOSED_LOCK.md")
    ap=p.HERE.parent/"api_cohort";d=p.e.read(ap/"analysis.json")
    assert d["complete"] and len(d["slots"])==6 and all(x["eligible"] for x in d["slots"])
    chains=[]
    for slot in d["slots"]:
        name="new_"+slot["id"]; path=ap/"parsed"/(slot["id"]+".json")
        q,_,ledger=p.type_init([path]);t.inputs[str(path)]=p.e.sha(path)
        soft={tuple(k.split("->")) for k,v in ledger.items() if v["types"]==["soft_facilitator"]}
        chains.extend([(name,a,p.e.new_graph(q),soft) for a in ("N_paired","type_witness")])
    # The imported run_batch takes ONE soft mask per batch; keep different proposals separate.
    for j in range(0,len(chains),2):
        pair=chains[j:j+2];t.soft=pair[0][3];assert pair[1][3]==t.soft
        for k in range(16):
            t.run([(name,(41320000+k,0,a,k+1,g,{},"acquisition")) for name,a,g,_ in pair])
        t.eval([(name,0,a,g) for name,a,g,_ in pair],p.MEAN_EVAL,24)
        print("completed closed",pair[0][0],flush=True)
    t.finish()
