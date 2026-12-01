"""Complete-bank, two-initialization descriptive course pairing. No study imports."""
import argparse
import hashlib
import json
import math
from pathlib import Path

SEEDS=(2026111801,2026111802)
COURSES=('ABCDE','BACDE')
ARMS=('O','F','N','ES')
METRICS=('R','Q','E','D','full','native_return')
BINARY=('E','D','full')
CONTRASTS=(('N','F'),('ES','F'),('N','O'),('ES','O'),('ES','N'))
FOCAL={'P1':(('A','B'),('B','A')),'P2':(('B','C'),('C','B'))}
T='ABCDE'
ZERO_TOLERANCE=1e-12

def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def mean(xs):return sum(xs)/len(xs)
def descriptive(xs):
 assert len(xs)==2
 return {'two_seed_values':xs,'equal_seed_mean':mean(xs),'range':[min(xs),max(xs)],'independent_initializations':2}
def delta_summary(xs):
 return {'mean':mean(xs),'positive':sum(x>ZERO_TOLERANCE for x in xs),'negative':sum(x< -ZERO_TOLERANCE for x in xs),'zero':sum(abs(x)<=ZERO_TOLERANCE for x in xs)}

def gate(census):
 assert census['bank']=='independent' and census['formal_acceptance'] is True
 assert census['stage'] in ('ppo_0064','ppo_0512','ppo_2560')
 assert census['status']=='COMPLETE_ALL16_CHAINS' and census['missing_count']==0 and not census['errors']
 chains=census['chains'];assert len(chains)==16
 indexed={}
 for chain in chains:
  key=(chain['seed'],chain['curriculum'],chain['perturbation'],chain['stream'])
  assert key not in indexed and not chain['errors']
  seed,course,pert,stream=key
  assert seed in SEEDS and course in COURSES and pert in FOCAL and stream in (0,1)
  assert chain['controller']==f'{course}_{seed}'
  assert isinstance(chain['checkpoint_sha256'],str) and len(chain['checkpoint_sha256'])==64
  offset=(10000 if pert=='P2' else 0)+1000*stream
  for phase,base,count in (('canonical',25700000,100),('acquisition',25500000,40),('frozen',25700000,100)):
   eligible=chain['eligible'][phase];excluded=chain['excluded'][phase]
   assert eligible and eligible==sorted(set(eligible)) and excluded==sorted(set(excluded))
   assert not set(eligible)&set(excluded)
   assert set(eligible)|set(excluded)=={base+offset+k for k in range(count)}
   assert chain['observed'][phase]==len(eligible)
  assert chain['eligible']['canonical']==chain['eligible']['frozen']
  indexed[key]=chain
 for pert in FOCAL:
  for stream in (0,1):
   selected=[indexed[(seed,course,pert,stream)] for seed in SEEDS for course in COURSES]
   assert all(c['eligible']==selected[0]['eligible'] and c['excluded']==selected[0]['excluded'] for c in selected)
 for seed in SEEDS:
  for course in COURSES:
   assert len({indexed[(seed,course,p,s)]['checkpoint_sha256'] for p in FOCAL for s in (0,1)})==1
 return indexed

def check_row(row,chain,stage,phase,world):
 assert (row['stage'],row['controller'],row['perturbation'],row['stream'],row['phase'],row['world'])==(stage,chain['controller'],chain['perturbation'],chain['stream'],phase,world)
 assert row['checkpoint_sha256']==chain['checkpoint_sha256'] and row['optimizer_steps']==0 and row['horizon']==10000
 assert set(row['arms'])==set(ARMS if phase=='frozen' else ('N','ES'))

def values(row):
 final=row['final_achievements'];assert set(final)==set(T)
 result={'R':row['R'],'Q':row['Q'],'E':int(bool(final['E'])),'D':int(bool(final['D'])),
         'full':int(all(bool(final[t]) for t in T)),'native_return':row['native_return']}
 assert all(math.isfinite(result[m]) for m in METRICS)
 result['final_hits']={t:bool(final[t]) for t in T}
 assert abs(result['Q']-sum(bool(final[t]) for t in T)/5)<1e-12
 depth=next((i for i,t in enumerate(T) if not final[t]),5)
 assert abs(result['R']-depth/5)<1e-12 and bool(row['E_hit'])==bool(final['E'])
 return result

def graph_summary(graph,pert,census_focal):
 alpha,beta=graph['alpha'],graph['beta'];assert len(alpha)==len(beta)==25
 assert all(a>0 and b>0 for a,b in zip(alpha,beta))
 posterior=[a/(a+b) for a,b in zip(alpha,beta)]
 focal=[]
 for kind,edge in zip(('omitted_positive','inserted_blocker'),FOCAL[pert]):
  i=T.index(edge[0])*5+T.index(edge[1]);active=posterior[i]>.5;entry=census_focal[kind]
  assert tuple(entry['edge'])==edge and entry['alpha']==alpha[i] and entry['beta']==beta[i]
  assert abs(entry['p']-posterior[i])<1e-12 and entry['active']==active
  positive,counter=entry['positive_events'],entry['counter_events']
  assert type(positive) is int and type(counter) is int and min(positive,counter)>=0
  if kind=='omitted_positive':
   assert alpha[i]==1+positive and beta[i]==9+counter
   repaired=active;assert repaired==(positive-counter>=9)
  else:
   assert alpha[i]==9+positive and beta[i]==1+counter
   repaired=not active;assert repaired==(counter-positive>=8)
  focal.append(dict(entry,repaired=repaired))
 missing=[];extra=[];edges=[]
 for a in T:
  for b in T:
   if a==b:continue
   i=T.index(a)*5+T.index(b);active=posterior[i]>.5;expected=a<b
   if expected and not active:missing.append([a,b])
   if active and not expected:extra.append([a,b])
   edges.append({'edge':[a,b],'alpha':alpha[i],'beta':beta[i],'p':posterior[i],'active':active,'canonical_expected_active':expected})
 fixed=sum(x['repaired'] for x in focal)
 return {'focal':focal,'focal_fixed_count':fixed,'focal_status':('none','partial','full')[fixed],
         'whole_graph_active_topology_equal':not missing and not extra,'whole_graph_reference':'canonical all-forward A..E DAG, all20 non-diagonal directed edges',
         'whole_graph_comparison':'active iff alpha/(alpha+beta) > 0.5; topology only, not alpha/beta or posterior numeric equality',
         'missing_canonical_edges':missing,'extra_noncanonical_edges':extra,'all20_non_diagonal_posteriors':edges}

def analyze(census,read_row):
 indexed=gate(census);stage=census['stage'];strata=[];graphs={}
 for seed in SEEDS:
  for pert in FOCAL:
   for stream in (0,1):
    chains={course:indexed[(seed,course,pert,stream)] for course in COURSES}
    final_graphs={}
    for course,chain in chains.items():
     world=chain['eligible']['acquisition'][-1];row=read_row(chain,'acquisition',world)
     check_row(row,chain,stage,'acquisition',world);final_graphs[course]=row['graphs_after']
     for arm in ('N','ES'):
      graph=final_graphs[course][arm]
      assert graph['arm']=='U' and not any(graph['pending_positive']) and not any(graph['pending_counter'])
      graphs[(seed,course,pert,stream,arm)]=graph_summary(graph,pert,chain['corruption_thresholds'][arm])
    paired=[]
    for world in chains['ABCDE']['eligible']['frozen']:
     raw={course:read_row(chain,'frozen',world) for course,chain in chains.items()}
     for course,row in raw.items():
      check_row(row,chains[course],stage,'frozen',world)
      assert row['graphs_after']==final_graphs[course]
      assert all(ar['selection_mode']=='ordinary' and ar['optimizer_steps']==0 for ar in row['arms'].values())
     courses={course:{arm:values(row['arms'][arm]) for arm in ARMS} for course,row in raw.items()}
     delta={arm:{metric:courses['BACDE'][arm][metric]-courses['ABCDE'][arm][metric] for metric in METRICS} for arm in ARMS}
     did={f'{arm}-{baseline}':{metric:delta[arm][metric]-delta[baseline][metric] for metric in METRICS} for arm,baseline in CONTRASTS}
     paired.append({'world':world,'courses':courses,'BACDE_minus_ABCDE':delta,'course_difference_in_differences':did})
    direct={};interactions={}
    for arm in ARMS:
     direct[arm]={}
     for metric in METRICS:
      item={'course_means':{course:mean([w['courses'][course][arm][metric] for w in paired]) for course in COURSES},'course_delta':delta_summary([w['BACDE_minus_ABCDE'][arm][metric] for w in paired])}
      if metric in BINARY:
       table={f'ABCDE{a}_BACDE{b}':sum(w['courses']['ABCDE'][arm][metric]==a and w['courses']['BACDE'][arm][metric]==b for w in paired) for a in (0,1) for b in (0,1)}
       assert sum(table.values())==len(paired);item['binary_paired_four_cells']=table
      direct[arm][metric]=item
    for arm,baseline in CONTRASTS:
     name=f'{arm}-{baseline}';interactions[name]={m:delta_summary([w['course_difference_in_differences'][name][m] for w in paired]) for m in METRICS}
    strata.append({'seed':seed,'perturbation':pert,'stream':stream,'scheduled_worlds':100,'excluded_count':len(chains['ABCDE']['excluded']['frozen']),'paired_worlds':len(paired),'eligible_world_ids':chains['ABCDE']['eligible']['frozen'],
                   'excluded_world_ids':chains['ABCDE']['excluded']['frozen'],'direct':direct,'interactions':interactions,'world_pairs_including_zero_and_negative':paired})
 seed_rows=[]
 for seed in SEEDS:
  for pert in FOCAL:
   streams=[r for r in strata if r['seed']==seed and r['perturbation']==pert];assert [r['stream'] for r in streams]==[0,1]
   direct={arm:{metric:{'course_means':{course:mean([r['direct'][arm][metric]['course_means'][course] for r in streams]) for course in COURSES},
                      'BACDE_minus_ABCDE':mean([r['direct'][arm][metric]['course_delta']['mean'] for r in streams])} for metric in METRICS} for arm in ARMS}
   interactions={f'{a}-{b}':{m:mean([r['interactions'][f'{a}-{b}'][m]['mean'] for r in streams]) for m in METRICS} for a,b in CONTRASTS}
   graph_rows={}
   for arm in ('N','ES'):
    graph_rows[arm]={}
    for course in COURSES:
     selected=[graphs[(seed,course,pert,s,arm)] for s in (0,1)]
     graph_rows[arm][course]={'graph_observations':2,'repeated_streams_not_independent_initializations':True,'mean_focal_fixed_count':mean([g['focal_fixed_count'] for g in selected]),
                            'focal_status_counts':{name:sum(g['focal_status']==name for g in selected) for name in ('full','partial','none')},'whole_graph_active_topology_equal_count':sum(g['whole_graph_active_topology_equal'] for g in selected)}
    graph_rows[arm]['BACDE_minus_ABCDE']={'mean_focal_fixed_count':graph_rows[arm]['BACDE']['mean_focal_fixed_count']-graph_rows[arm]['ABCDE']['mean_focal_fixed_count'],
                                       'whole_graph_active_topology_equal_fraction':(graph_rows[arm]['BACDE']['whole_graph_active_topology_equal_count']-graph_rows[arm]['ABCDE']['whole_graph_active_topology_equal_count'])/2,
                                       'focal_full_fraction':(graph_rows[arm]['BACDE']['focal_status_counts']['full']-graph_rows[arm]['ABCDE']['focal_status_counts']['full'])/2}
   seed_rows.append({'seed':seed,'perturbation':pert,'stream_aggregation':'equal weights 1/2, NOT pooled-world weighting','stream_denominators':[{'stream':r['stream'],'eligible_worlds':r['paired_worlds'],'binary_counts':{arm:{m:r['direct'][arm][m]['binary_paired_four_cells'] for m in BINARY} for arm in ARMS}} for r in streams],
                     'direct':direct,'interactions':interactions,'graph_repair':graph_rows})
 two_seed=[]
 for pert in FOCAL:
  rows=[r for r in seed_rows if r['perturbation']==pert];assert [r['seed'] for r in rows]==list(SEEDS)
  two_seed.append({'perturbation':pert,'seed_order':list(SEEDS),
                   'direct':{arm:{m:descriptive([r['direct'][arm][m]['BACDE_minus_ABCDE'] for r in rows]) for m in METRICS} for arm in ARMS},
                   'interactions':{f'{a}-{b}':{m:descriptive([r['interactions'][f'{a}-{b}'][m] for r in rows]) for m in METRICS} for a,b in CONTRASTS},
                   'graph_repair_course_delta':{arm:{metric:descriptive([r['graph_repair'][arm]['BACDE_minus_ABCDE'][metric] for r in rows]) for metric in ('mean_focal_fixed_count','whole_graph_active_topology_equal_fraction','focal_full_fraction')} for arm in ('N','ES')}})
 graph_pairs=[]
 for seed in SEEDS:
  for pert in FOCAL:
   for stream in (0,1):
    for arm in ('N','ES'):
     courses={course:graphs[(seed,course,pert,stream,arm)] for course in COURSES}
     graph_pairs.append({'seed':seed,'perturbation':pert,'stream':stream,'arm':arm,'graphs_per_course':1,'courses':courses,
                         'BACDE_minus_ABCDE_focal_fixed_count':courses['BACDE']['focal_fixed_count']-courses['ABCDE']['focal_fixed_count'],
                         'BACDE_minus_ABCDE_whole_graph_active_topology_equal':int(courses['BACDE']['whole_graph_active_topology_equal'])-int(courses['ABCDE']['whole_graph_active_topology_equal'])})
 return {'schema':'complete-primary-course-pairs/v1','bank':'independent','stage':stage,'complete_all16_census_gate':True,'independent_initializations':2,
         'strata':strata,'equal_stream_seed_rows':seed_rows,'two_seed_descriptive_rows':two_seed,'graph_pairs_one_per_chain_not_world':graph_pairs,
         'statistical_contract':{'direction':'BACDE minus ABCDE','zero_classification_tolerance':ZERO_TOLERANCE,'P1_P2_never_pooled':True,'streams_and_worlds_are_repeated_conditions_not_independent_policies':True,'CI_or_significance':None,'full_reconstructed_as':'all final_achievements A..E, not E alone','focal_full_is_not_whole_graph_active_topology_equal':True,'whole_graph_active_threshold':'strict posterior > 0.5 across all20 non-diagonal directed edges; not numeric parameter equality'}}

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--census',type=Path,required=True);parser.add_argument('--root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
 root=args.root.resolve();out=args.output.resolve();assert root!=out and root not in out.parents,'Output must be outside read-only bank'
 census=load(args.census);indexed=gate(census)
 for course in COURSES:
  for seed in SEEDS:
   chain=indexed[(seed,course,'P1',0)]
   assert digest(root/'comparable'/census['stage']/(chain['controller']+'.pt'))==chain['checkpoint_sha256']
 def reader(chain,phase,world):return load(root/'primary_measurement'/census['stage']/chain['controller']/chain['perturbation']/f"stream_{chain['stream']}"/phase/f'world_{world}.json')
 result=analyze(census,reader);result['inputs']={'census':str(args.census),'census_sha256':digest(args.census),'root':str(root),'script_sha256':digest(Path(__file__))}
 out.parent.mkdir(parents=True,exist_ok=True);temp=out.with_suffix(out.suffix+'.tmp');temp.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');temp.replace(out)
 print(json.dumps({'stage':result['stage'],'strata':len(result['strata']),'seed_P_rows':len(result['equal_stream_seed_rows']),'independent_initializations':2,'output':str(out)}))

if __name__=='__main__':main()
