"""Run the registered native22 studies on the pinned Ubuntu runtime, not a training loop."""
import argparse, collections, copy, gzip, json, os, sys, time
from pathlib import Path

HERE=Path(__file__).resolve().parent
R2=Path(os.environ.get("NATIVE22_R2",str(HERE.parents[2]/"revision_neucom_20261119_round2"/"compute")))
sys.path.insert(0,str(R2))
import torch
import eval_selector22 as e
from audit_selector22 import verify_row

W,T,P,L="collect_wood","place_table","make_wood_pickaxe","make_wood_sword"
C,S,D=e.COW,e.SWORD,"collect_diamond"
FIT=e.FITS
SCENARIOS=("intact","single","double","missing","combined")
FORK=((W,T),(T,P),(T,L))
FOCAL=FORK+((S,C),(D,C))
MEAN_EVAL=range(41304000,41304024)
COMPLEX_EVAL=range(41314000,41314024)

def emit(path,v):
    with path.open("x",encoding="utf8") as f: json.dump(v,f,indent=2,allow_nan=False)

def rows(path):
    with path.open() as f: return [json.loads(x) for x in f]

def type_init(paths):
    raw,proj,labels=[],[],[]
    for path in paths:
        z=e.read(path)["edge_priors"];pairs={(x["from_achievement"],x["to_achievement"]):x for x in z}
        assert len(pairs)==len(z) and all(i!=j and i in e.IDX and j in e.IDX for i,j in pairs)
        q={(a,b):pairs[a,b]["prior_probability"] if (a,b) in pairs else .01 for a in e.TARGETS for b in e.TARGETS if a!=b}
        types={k:x["edge_type"] for k,x in pairs.items()}
        assert set(types.values())<={"none","hard_prerequisite","soft_facilitator","unlock","contextual_dependency"}
        raw.append(q);proj.append({k:(.01 if types.get(k)=="soft_facilitator" else v) for k,v in q.items()});labels.append(types)
    def mean(v):return {k:sum(q[k] for q in v)/len(v) for k in v[0]}
    raw,proj=map(mean,(raw,proj))
    return raw,proj,{f"{a}->{b}":{"types":[p.get((a,b),"omitted") for p in labels],"raw":v,"projected":proj[a,b]} for (a,b),v in raw.items()}

def scaffold(case):
    assert case in SCENARIOS
    q={k:.8 for k in FORK}
    if case in ("missing","combined"):del q[W,T]
    if case in ("single","double","combined"):q[S,C]=.6
    if case in ("double","combined"):q[D,C]=.6
    return e.new_graph(q)

def test():
    raw,pr,labels=type_init(e.PRIOR_PATHS)
    assert raw==e.load_prior()[0] and pr[S,C]==.01 and abs(raw[S,C]-.60)<1e-10
    mask={n:False for n in e.TARGETS}
    for case in SCENARIOS:
        g=scaffold(case);provider=e.TargetProvider(g,mutable=False)
        candidates=e.frontier_candidates(provider,mask,{},1,set(),set())
        assert any(x["probe_target"]==C for x in candidates)==(case=="single")
        assert (provider.distribution(mask,0)[e.IDX[T]]>0)==(case in ("missing","combined"))
        assert not any(provider.distribution(mask,0)[e.IDX[x]] for x in (L,P))
        assert provider.distribution(mask,0)[e.IDX["collect_drink"]]>0
    return {"archived_projection":True,"candidate_count_and_fork":True}

class Trial:
    def __init__(self,part,fit):
        self.part,self.fit=part,fit
        base=(HERE if part!="complex" else HERE.parent/"complex_structures")
        self.out=base/f"{part}_{fit}";self.out.mkdir(exist_ok=False)
        self.started=time.time();self.n=0;self.actions=0;self.resets={};self.inputs={}
        cp=R2/f"controller_{fit}/checkpoint.pt"
        self.checkpoint=e.sha(cp)
        assert self.checkpoint==e.read(R2/"selector22_formal/protocol.json")["fit_checkpoint_hashes"][str(fit)]
        data=torch.load(cp,map_location="cpu",weights_only=False)
        assert data["seed"]==fit and data["completed_updates"]==4000 and tuple(data["target_order"])==e.TARGETS
        self.model=e.make_model().cuda().eval();self.model.load_state_dict(data["model"])
        self.soft=e.load_prior()[1];self.f=gzip.open(self.out/"trajectories.jsonl.gz","xt",encoding="utf8",compresslevel=3)
        self.contract={"runner":e.sha(Path(__file__)),"lock":e.sha(base/"LOCK.md"),"checkpoint":self.checkpoint,
                       "engine":e.sha(R2/"eval_selector22.py"),"controller_runner":e.sha(R2/"neural22.py"),"target_order":e.TARGETS,"KAT":test()}
        prior_contract=e.read(R2/"selector22_formal/protocol.json")
        assert self.contract["engine"]=="f7ba46eb4885c9ac0c95b4dc0b64db07fc3ddbec7275a32f43757ab2e326a05d"
        emit(self.out/"start.json",self.contract)
    def run(self,items):
        # tuple: condition, standard engine's spec. Never expose a condition label to model.
        ans=e.run_batch(self.model,[sp for _,sp in items],self.soft)
        for (cond,spec),r in zip(items,ans):
            verify_row(r)
            assert self.resets.setdefault(r["seed"],r["reset_state_sha256"])==r["reset_state_sha256"]
            self.n+=1;self.actions+=r["native_steps"]
            self.f.write(json.dumps(dict(r,condition=cond,fit=self.fit),separators=(",",":"),allow_nan=False)+"\n")
        self.f.flush()
        return ans
    def eval(self,chains,seeds,blocks):
        for j in range(0,len(seeds),blocks):
            self.run([(cond,(seeds[k],s,arm,k+1,g,{},"frozen"))
                      for cond,s,arm,g in chains for k in range(j,min(j+blocks,len(seeds)))])
    def finish(self):
        self.f.close()
        emit(self.out/"complete.json",{"episodes":self.n,"native_actions":self.actions,"seconds":time.time()-self.started,
             "inputs":self.inputs,"trajectory_sha256":e.sha(self.out/"trajectories.jsonl.gz"),"cuda":torch.cuda.get_device_name(),
             "peak_allocated_cuda_bytes":torch.cuda.max_memory_allocated(),"affinity":sorted(os.sched_getaffinity(0))})

def mean(t):
    q,p,ledger=type_init(e.PRIOR_PATHS);fit=t.fit
    emit(t.out/"projection.json",ledger)
    old=R2/f"selector22_formal/fit_{fit}"
    prev=rows(old/"acquisition.jsonl"); old_final=rows(old/"frozen_graphs.jsonl")
    t.inputs={str(z):e.sha(z) for z in [*e.PRIOR_PATHS,old/"acquisition.jsonl",old/"frozen_graphs.jsonl"]}
    archived={(r["stream"],r["arm"]):r for r in old_final}
    past={(r["stream"],r["seed"]):r for r in prev if r["arm"]=="N_paired"}
    learned=[e.new_graph(p),e.new_graph(p)]
    for k in range(16):
        result=t.run([("projected_paired",(e.ACQ[s][k],s,"N_paired",k+1,g,{},"acquisition")) for s,g in enumerate(learned)])
        for r in result:
            a=past[r["stream"],r["seed"]]
            assert all(r[x]==a[x] for x in ("reset_state_sha256","primitive_uniform_sha256","decision_uniform_sha256"))
        if k%4==0:print("projected acquisition",k+1,flush=True)
    for s in range(2):
        saved={}
        for arm in ("N_paired","type_witness"):
            chain=[r for r in prev if r["arm"]==arm and r["stream"]==s]
            assert chain[0]["graph_start"]==e.new_graph(q).to_json() and chain[-1]["graph_end"]==archived[s,arm]["graph"]
            assert [r["seed"] for r in chain]==list(e.ACQ[s])
            saved[arm]=e.GraphState.from_json(archived[s,arm]["graph"])
        graphs={"raw_fixed":e.new_graph(q),"projected_fixed":e.new_graph(p),"raw_paired":saved["N_paired"],
                "projected_paired":learned[s],"raw_type_witness":saved["type_witness"]}
        t.eval([(name,s,name,g) for name,g in graphs.items()],MEAN_EVAL,8)

def individual(t,api):
    paths={f"archive_{i}":p for i,p in enumerate(e.PRIOR_PATHS,1)}
    if api:
        ap=HERE.parent/"api_cohort";d=e.read(ap/"analysis.json")
        assert d["complete"] and len(d["slots"])==6
        paths={("new_"+x["id"]):ap/"parsed"/(x["id"]+".json") for x in d["slots"] if x["eligible"]}
        t.inputs[str(ap/"analysis.json")]=e.sha(ap/"analysis.json")
        emit(t.out/"slots.json",[{k:x[k] for k in ("id","requested_model","eligible","status")} for x in d["slots"]])
    for name,path in paths.items():
        q,p,ledger=type_init([path]);emit(t.out/(name+"_projection.json"),ledger);t.inputs[str(path)]=e.sha(path)
        t.eval([(name,0,arm,e.new_graph(v)) for arm,v in (("raw_fixed",q),("projected_fixed",p))],MEAN_EVAL,24)
        print("completed",name,flush=True)

def complex_test(t):
    chains=[(case,s,arm,scaffold(case),{}) for case in SCENARIOS for s in range(2) for arm in ("N_paired","ES_paired")]
    for k in range(32):
        t.run([(case,(41310000+100*s+k,s,arm,k+1,g,h,"acquisition")) for case,s,arm,g,h in chains])
        if k%4==0:print("complex acquisition",k+1,flush=True)
    for s in range(2):
        t.eval([(c,s,a,g) for c,s1,a,g,_ in chains if s1==s],COMPLEX_EVAL,4)
        print("complex frozen stream",s,flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("part",choices=["mean","individual","fresh","complex","kat"]);a.add_argument("fit",type=int,choices=FIT)
    x=a.parse_args()
    os.sched_setaffinity(0,set(range(0,6)) if x.fit==FIT[0] else set(range(6,12)))
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.cuda.set_per_process_memory_fraction(.20)
    if x.part=="kat":print(test());sys.exit()
    t=Trial(x.part,x.fit)
    if x.part=="mean":mean(t)
    elif x.part=="complex":complex_test(t)
    else:individual(t,x.part=="fresh")
    t.finish()
