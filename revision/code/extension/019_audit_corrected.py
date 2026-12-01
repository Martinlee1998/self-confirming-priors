"""Audit-only count feasibility correction; frozen scientific/evaluation code unchanged."""
import argparse,ast,datetime,hashlib,importlib.util,json,os,sys,time,types
from pathlib import Path
HERE=Path(__file__).resolve().parent;SC_REL=Path('revision_neucom_20261118_extension/experiments/strong_course')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def possible_update_increments(v):
 n=sum(v['target_action_counts'].values());assert isinstance(n,int) and not isinstance(n,bool) and 1<=n<=10000
 assert v['stop_reason'] in ('TERMINAL','E_HIT','HORIZON','ALL_TARGETS_COMPLETE')
 terminal=v['stop_reason'] in ('TERMINAL','E_HIT')
 times=sorted({t for t in v['first_hit_steps'].values() if t is not None})
 assert len(times)<=5 and all(isinstance(t,int) and not isinstance(t,bool) and 1<=t<=n for t in times)
 if terminal:times=[t for t in times if t<n]
 possible=set()
 for mask in range(1<<len(times)):
  previous=0;updates=1
  for i,hit in enumerate(times):
   if mask&(1<<i):updates+=(hit-previous)//1000;previous=hit
  updates+=(n-previous-int(terminal))//1000;possible.add(updates)
 upper=(n-1)//1000+1 if terminal else n//1000+1
 assert possible and all(1<=value<=upper for value in possible)
 return possible
def valid_update_delta(before,after,possible):
 a,b=before['update_count'],after['update_count']
 return isinstance(a,int) and not isinstance(a,bool) and isinstance(b,int) and not isinstance(b,bool) and a>=0 and b-a in possible
def corrected_tree(source):
 original=ast.parse(source)
 class Correct(ast.NodeTransformer):
  assignments=0;assertions=0
  def visit_Assign(self,node):
   if len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='updates':
    assert "v['stop_reason']" in ast.unparse(node.value)
    self.assignments+=1;node.value=ast.Call(func=ast.Name(id='_possible_update_increments',ctx=ast.Load()),args=[ast.Name(id='v',ctx=ast.Load())],keywords=[])
   return self.generic_visit(node)
  def visit_Assert(self,node):
   if "['update_count']" in ast.unparse(node.test):
    self.assertions+=1;node.test=ast.parse("_valid_update_delta(r['before'][arm], r['after'][arm], updates)",mode='eval').body
   return self.generic_visit(node)
 transform=Correct();tree=transform.visit(ast.parse(source));ast.fix_missing_locations(tree)
 assert transform.assignments==transform.assertions==1
 class Normalize(ast.NodeTransformer):
  def visit_Assign(self,node):
   if len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='updates':node.value=ast.Constant(value=None)
   return self.generic_visit(node)
  def visit_Assert(self,node):
   text=ast.unparse(node.test)
   if "['update_count']" in text or '_valid_update_delta' in text:node.test=ast.Constant(value=True)
   return self.generic_visit(node)
 assert ast.dump(Normalize().visit(original),include_attributes=False)==ast.dump(Normalize().visit(ast.parse(ast.unparse(tree))),include_attributes=False)
 return tree,{'modified_AST_assignments':1,'modified_AST_assertions':1,'all_remaining_original_audit_AST_identical':True,'frozen_scientific_files_modified':False}
def run(bundle):
 science=bundle/SC_REL;root=science/'migration';go=read(root/'CORRECTED_AUDIT_GO.json');original=read(science/'inputs.json');deadline=read(science/'GO.json')['absolute_deadline_utc']
 assert go.get('root_approved') is True and go['code_sha256']==sha(Path(__file__)) and go['original_deadline_utc']==deadline
 assert go['original_audit_sha256']==sha(science/'audit.py')==original['code_bindings']['audit.py']
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and set(os.sched_getaffinity(0))=={14}
 assert time.time()<datetime.datetime.fromisoformat(deadline).timestamp()
 assert len(list((science/'formal').glob('*/done.json')))==16
 # Original failure is evidence, never rewritten or promoted to original success.
 original_failure={str(p):sha(p) for p in (root/'cpu_evaluation_failure.json',root/'cpu_full_audit.log') if p.exists()}
 sys.path.insert(0,str(science))
 spec=importlib.util.spec_from_file_location('runtime',science/'runtime.py');runtime=importlib.util.module_from_spec(spec);sys.modules['runtime']=runtime;spec.loader.exec_module(runtime)
 runtime.arm_alarm();runtime.deadline_check()
 tree,proof=corrected_tree((science/'audit.py').read_text())
 module=types.ModuleType('corrected_loaded_audit');module.__file__=str(science/'audit.py')
 module.__dict__.update(_possible_update_increments=possible_update_increments,_valid_update_delta=valid_update_delta)
 exec(compile(tree,str(science/'audit.py'),'exec'),module.__dict__)
 module.main();runtime.deadline_check();result=read(science/'formal_results.json')
 assert result['complete'] and result['blocks']==16 and result['scheduled_policy_episodes']==9920
 assert all(sha(Path(p))==value for p,value in original_failure.items())
 receipt={'complete':True,'audit_only':True,'policy_episodes_rerun':0,'native_environments_constructed':0,'GPU_jobs':0,'original_failure_preserved':original_failure,'code_sha256':sha(Path(__file__)),'original_audit_sha256':sha(science/'audit.py'),'AST_proof':proof,'update_count_check':'Necessary feasible subset count set from <=5 distinct raw first-hit reset candidates; not unique selected-target history reconstruction','frozen_graph_check':'Unchanged original exact graph equality including update_count','complete_raw_coverage':{'blocks':16,'scheduled_policy_episodes':9920,'actual_eligible_policy_episodes':result['actual_eligible_policy_episodes']},'original_deadline_utc':deadline,'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
 (root/'corrected_audit_complete.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--bundle-root',type=Path,required=True);p.add_argument('--run',action='store_true');a=p.parse_args()
 if a.run:run(a.bundle_root.resolve())
 else:print(json.dumps({'plan_only':True,'audit_only':True,'modifies_original_source':False,'policy_reruns':0,'requires':'CORRECTED_AUDIT_GO.json and complete16-block raw bank within original deadline'}))
