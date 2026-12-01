"""Targeted independent numeric backcheck from complete raw records; no study imports."""
import collections
import itertools
import json
import math
from pathlib import Path
import statistics
import time

EXT=Path(__file__).resolve().parents[2]
EXP=EXT/'experiments'
NODES=json.loads((EXT.parent/'experiments/alpagd_rl/reference/alpagd_reference_graph_crafter_v1.json').read_text())['nodes']
INDEX={n:i for i,n in enumerate(NODES)}
FOCAL=('make_iron_sword','eat_cow')

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):
 with p.open(encoding='utf-8') as f:return [json.loads(line) for line in f if line.strip()]
def mean(v):return sum(v)/len(v)
def p(g,a,b):
 i=INDEX[a]*22+INDEX[b];return g['alpha'][i]/(g['alpha'][i]+g['beta'][i])
def active(g):return {(a,b) for a in NODES for b in NODES if a!=b and p(g,a,b)>.5}
def prior_graph(q):return {'alpha':[10*q.get((a,b),.01) for a in NODES for b in NODES],'beta':[10*(1-q.get((a,b),.01)) for a in NODES for b in NODES]}

def signature5(g):
 out=[]
 for mask in itertools.product((False,True),repeat=5):
  unfinished=[i for i in range(5) if not mask[i]]
  if not unfinished:continue
  def prob(i,j):return g['alpha'][5*i+j]/(g['alpha'][5*i+j]+g['beta'][5*i+j])
  eligible=[j for j in unfinished if not any(i!=j and prob(i,j)>.5 for i in unfinished)]
  if not eligible:
   scores={j:sum(prob(i,j) for i in unfinished if i!=j) for j in unfinished};minimum=min(scores.values())
   eligible=[j for j in unfinished if math.isclose(scores[j],minimum,abs_tol=1e-12)]
  out.append(tuple(1/len(eligible) if i in eligible else 0. for i in range(5)))
 return out

def native_stats(acq,evaluation,initial,kind,rule,pool):
 assert len(acq)==(16 if kind=='individual' else 20) and len(evaluation)==24
 previous=initial;dose=0;cross=0;frozen=acq[-1]['graph']
 for r in acq+evaluation:
  assert set(r['counts'])==set(NODES) and len(r['trace'])<=1024 and len(r['decisions'])<=24
  assert all(d['response']['native_steps']<=192 for d in r['decisions'])
  hit={n:t['step'] for t in r['trace'] for n in t['first_hits']}
  pool.update((a,b) for a in NODES for b in NODES if a!=b and b in hit and (a not in hit or hit[b]<hit[a]))
 for r in acq:
  hit={n:t['step'] for t in r['trace'] for n in t['first_hits']}
  if kind=='mean':witnesses=r['audit_witnesses']
  elif kind=='individual':witnesses=r['witnesses']
  else:witnesses=[{'source':a,'target':b,'beta_added':int(rule=='witness')} for a,b,_ in r['censored_witness']]
  seen=set()
  for w in witnesses:
   a,b=w['source'],w['target'];assert (a,b) not in seen;seen.add((a,b))
   assert p(previous,a,b)>.5 and b in hit and a not in hit and r['counts'][a]==0
   added=w['beta_added'];assert added==int(rule in ('audit','witness'))
   dose+=added
   if added:
    i=INDEX[a]*22+INDEX[b];g=r['graph'];paired=g['alpha'][i]/(g['alpha'][i]+g['beta'][i]-1)
    cross+=int(paired>.5 and p(g,a,b)<=.5)
  previous=r['graph']
 for r in evaluation:assert r['graph']==frozen and r['update'] is None
 hits={r['seed']:sum(v>0 for v in r['counts'].values()) for r in evaluation}
 cows={r['seed']:int(r['counts']['eat_cow']>0) for r in evaluation}
 return {'mean_hits':mean(list(hits.values())),'hits':hits,'cow_hits':sum(cows.values()),'acquisition_actions':sum(len(r['trace']) for r in acq),'frozen_actions':sum(len(r['trace']) for r in evaluation),'dose':dose,'direct_crossing_events':cross,'focal_p':p(frozen,*FOCAL),'initial_focal_active':p(initial,*FOCAL)>.5,'initial_active':active(initial),'final_active':active(frozen),'frozen_graph':frozen}

def zero_equal(left,right):
 keys=('seed','choice_seed','counts','graph','decisions','trace','update','reset_semantic_sha256')
 assert len(left)==len(right)
 return all(all(a.get(k)==b.get(k) for k in keys) for a,b in zip(left,right))

def native():
 result={};pools=collections.defaultdict(set);allstats={}
 for condition,base in [('stable',EXP/'native_determinism/legacy_recheck'),('original',EXP)]:
  for kind,arms,rule in [('mean',('N','blind_probe','soft_probe'),'audit'),('second_family',('N','blind_probe'),'witness')]:
   root=base/kind if condition=='stable' else EXP/('native_witness' if kind=='mean' else 'second_family')
   if kind=='mean':
    proposals=[read(EXT.parent/f'results/alpagd_g7_prompt_schema_repair_capture_v1/parsed_outputs/repair_prior_{i}.json') for i in (1,2,3)]
    qs=[{(e['from_achievement'],e['to_achievement']):e['prior_probability'] for e in v['edge_priors']} for v in proposals]
    q={(a,b):sum(v.get((a,b),.01) for v in qs)/3 for a in NODES for b in NODES if a!=b}
   else:q={(e['source'],e['target']):e['q'] for e in read(EXP/'second_family/prior.json')}
   initial=prior_graph(q);cells={};zeros=[];contrast={};negative_worlds={}
   for arm in arms:
    deltas=[];losses=0
    for stream in range(4):
     paired_rows=None;stats={}
     for updater in ('paired',rule):
      if kind=='mean':
       acq=rows(root/f'acquisition_{arm}_{updater}_s{stream}.jsonl');evaluation=rows(root/f'evaluation_{arm}_{updater}_s{stream}.jsonl')
      else:
       folder=root/'native'/f'{arm}_{updater}_{stream}';acq=[read(x) for x in sorted(folder.glob('acq_*.json'))];evaluation=[read(x) for x in sorted(folder.glob('eval_*.json'))]
      s=native_stats(acq,evaluation,initial,kind,updater,pools[(condition,kind)]);cells[(arm,updater,stream)]=s;stats[updater]=s
      if updater=='paired':paired_rows=acq+evaluation
      elif arm=='N' and not s['dose']:zeros.append({'stream':stream,'exact_recorded_trajectory_equal':zero_equal(paired_rows,acq+evaluation)})
     a,b=stats['paired'],stats[rule];assert a['hits'].keys()==b['hits'].keys()
     perworld=[b['hits'][w]-a['hits'][w] for w in a['hits']];deltas.append(mean(perworld));losses+=sum(d<0 for d in perworld)
    contrast[arm]=deltas;negative_worlds[arm]=losses
   out={'chains':len(cells),'acquisition_episodes':len(cells)*20,'frozen_episodes':len(cells)*24,'unique_frozen_maps':24,'initial_active_edges':len(active(initial)),
        'W_minus_P_by_stream':contrast,'losing_graph_map_comparisons':negative_worlds,'ordinary_zero_dose_checks':zeros,
        'cells':[dict(arm=a,updater=u,stream=s,**{k:v for k,v in x.items() if k not in ('hits','initial_active','final_active','frozen_graph')}) for (a,u,s),x in cells.items()]}
   result[f'{condition}_{kind}']=out;allstats[(condition,kind)]=cells
 # Corpus refutations are computed independently from raw first-hit order, separately per condition/panel.
 for (condition,kind),cells in allstats.items():
  rule='audit' if kind=='mean' else 'witness';counts={}
  for arm in sorted({k[0] for k in cells}):
   counts[arm]={}
   for updater in ('paired',rule):
    ss=[s for (a,u,_),s in cells.items() if a==arm and u==updater]
    counts[arm][updater]={'removed_initial_edges':sum(len(s['initial_active']-s['final_active']) for s in ss),'new_refuted_blockers':sum(len((s['final_active']-s['initial_active'])&pools[(condition,kind)]) for s in ss),
                          'mean_hits':mean([s['mean_hits'] for s in ss]),'cow_hits':sum(s['cow_hits'] for s in ss),'focal_neutralized':sum(s['initial_focal_active'] and s['focal_p']<=.5 for s in ss),
                          'dose':sum(s['dose'] for s in ss),'crossing_events':sum(s['direct_crossing_events'] for s in ss),'acquisition_actions':sum(s['acquisition_actions'] for s in ss),'frozen_actions':sum(s['frozen_actions'] for s in ss)}
  result[f'{condition}_{kind}']['aggregate']=counts
 return result

def individual(root=None):
 root=EXP/'native_determinism/recheck' if root is None else root;inputs=read(root/'inputs.json');slots=inputs['slots'];pool=set();cells={};zero=[];contrasts={}
 assert len(slots)==9 and sum(s['eligible'] for s in slots)==7
 for slot in slots:
  if not slot['eligible']:continue
  initial=prior_graph({tuple(k.split('->')):v for k,v in slot['q'].items()});contrasts[slot['id']]={}
  for arm in ('N','blind_probe'):
   deltas=[]
   for stream in (0,1):
    reference=None;pair={}
    for updater in ('paired','audit'):
     folder=root/'formal'/slot['id']/f'{arm}_{updater}'/f'stream_{stream}'
     acq=rows(folder/'acquisition.jsonl');evaluation=rows(folder/'evaluation.jsonl')
     stats=native_stats(acq,evaluation,initial,'individual',updater,pool);cells[(slot['id'],arm,updater,stream)]=stats;pair[updater]=stats
     if updater=='paired':reference=acq+evaluation
     elif arm=='N' and stats['dose']==0:zero.append(zero_equal(reference,acq+evaluation))
    assert pair['paired']['hits'].keys()==pair['audit']['hits'].keys()
    deltas.append(mean([pair['audit']['hits'][w]-pair['paired']['hits'][w] for w in pair['paired']['hits']]))
   contrasts[slot['id']][arm]=deltas
 aggregates={}
 for arm in ('N','blind_probe'):
  for updater in ('paired','audit'):
   selected=[s for (_,a,u,_),s in cells.items() if a==arm and u==updater]
   aggregates[f'{arm}_{updater}']={'mean_hits':mean([s['mean_hits'] for s in selected]),'removed_initial_edges':sum(len(s['initial_active']-s['final_active']) for s in selected),'new_refuted_blockers':sum(len((s['final_active']-s['initial_active'])&pool) for s in selected),'cow_hits':sum(s['cow_hits'] for s in selected),'dose':sum(s['dose'] for s in selected),'crossing_events':sum(s['direct_crossing_events'] for s in selected),'acquisition_actions':sum(s['acquisition_actions'] for s in selected),'frozen_actions':sum(s['frozen_actions'] for s in selected)}
 focal=[dict(slot=slot,selector=arm,stream=stream,focal_p=s['focal_p'],cow_hits=s['cow_hits'],mean_hits=s['mean_hits']) for (slot,arm,u,stream),s in cells.items() if u=='audit' and s['initial_focal_active']]
 return {'registered':9,'eligible':[s['id'] for s in slots if s['eligible']],'invalid':[s['id'] for s in slots if not s['eligible']],'chains':len(cells),'acquisition_episodes':len(cells)*16,'frozen_episodes':len(cells)*24,'unique_frozen_maps':24,'N_zero_dose_exact_equal':zero,'W_minus_P_by_proposal_and_selector':contrasts,'aggregates':aggregates,'initially_focal_blocked_witness_chains':focal}

def initial_native():
 root=EXP/'native_blind';acq=rows(root/'acquisition.jsonl');evaluation=rows(root/'evaluation.jsonl')
 assert len(acq)==64 and len(evaluation)==32
 groups={}
 for arm in ('N','ES','soft_probe','blind_probe'):
  train=[r for r in acq if r['arm']==arm];test=[r for r in evaluation if r['arm']==arm]
  assert len(train)==16 and len(test)==8
  groups[arm]={'achievement_hits':sum(sum(v>0 for v in r['counts'].values()) for r in train),'acquisition_actions':sum(len(r['trace']) for r in train),
               'cow_hit_worlds':sum(r['counts']['eat_cow']>0 for r in train),'sword_hit_worlds':sum(r['counts']['make_iron_sword']>0 for r in train),
               'cow_without_sword_worlds':sum(r['counts']['eat_cow']>0 and r['counts']['make_iron_sword']==0 for r in train),
               'frozen_hits_by_stream':{str(s):[sum(v>0 for v in r['counts'].values()) for r in test if r['stream']==s] for s in (0,1)}}
 return {'acquisition':64,'frozen':32,'unique_acquisition_worlds':len({r['seed'] for r in acq}),'unique_frozen_worlds':len({r['seed'] for r in evaluation}),
         'native_actions':sum(len(r['trace']) for r in acq+evaluation),'groups':groups,'raw_ES_definition':'memoryless historical frontier with empty history/world1 and max2; not full historical ES'}

def adaptive():
 root=EXP/'adaptive_probe/received/formal';summary=read(EXP/'adaptive_probe/results.json');arms=('N','E','G','F','GF');chains=[]
 for folder in sorted(root.iterdir()):
  if not folder.is_dir():continue
  prior,controller,stream=folder.name.split('_');controller=int(controller);stream=int(stream)
  acq=[read(p) for p in sorted(folder.glob('acq_*.json'))];evaluation=[read(p) for p in sorted(folder.glob('eval_*.json'))]
  assert len(acq)==40 and len(evaluation)==100 and all(r['eligible'] for r in acq+evaluation)
  x,y=('A','B') if prior=='P1' else ('B','C');i='ABCDE'.index(x)*5+'ABCDE'.index(y);j='ABCDE'.index(y)*5+'ABCDE'.index(x)
  frozen=acq[-1]['after'];initial=acq[0]['before'];firstfull={a:None for a in arms};relapses=[]
  def status(g):return ('none','partial','full')[int(g['alpha'][i]>g['beta'][i])+int(g['alpha'][j]<=g['beta'][j])]
  for number,r in enumerate(acq,1):
   for a in arms:
    hit=r['arms'][a]['first_hit_steps']
    # Only focal counts checked here: do not repeat the prior all25-coordinate certification.
    for source,target,index in ((x,y,i),(y,x,j)):
     u,v=hit[source],hit[target]
     assert r['after'][a]['alpha'][index]-r['before'][a]['alpha'][index]==int(u is not None and v is not None and u<v)
     assert r['after'][a]['beta'][index]-r['before'][a]['beta'][index]==int(u is not None and v is not None and u>v)
    if status(r['after'][a])=='full' and firstfull[a] is None:firstfull[a]=number
    if firstfull[a] is not None and status(r['after'][a])!='full':relapses.append([a,number])
  R={a:[] for a in arms};actions={a:{phase:0 for phase in ('acquisition','frozen')} for a in arms};offers={a:collections.Counter() for a in arms};ordinarytargets=collections.Counter();no_second=collections.Counter();ordered=collections.Counter()
  for phase,rr in [('acquisition',acq),('frozen',evaluation)]:
   for r in rr:
    if phase=='frozen':assert r['before']==r['after']==frozen
    for a in arms:
     v=r['arms'][a];final=v['final_achievements'];depth=next((k for k,t in enumerate('ABCDE') if not final[t]),5)/5
     assert abs(v['R']-depth)<1e-12;actions[a][phase]+=sum(v['target_action_counts'].values())
     if phase=='frozen':R[a].append(depth);assert v['selection_mode']=='ordinary' and not v['es_challenges']
     else:
      assert all(d['ordinary_gate']==(a in ('G','GF') and n==0) for n,d in enumerate(v['decisions']))
      if a=='G':ordinarytargets[v['decisions'][0]['target']]+=1
      if a!='N':no_second[a]+=int(len(v['decisions'])<2)
      h=v['first_hit_steps'];ordered[a]+=int(h[x] is not None and h[y] is not None and h[x]<h[y])
      for offer in v['es_challenges']:
       if offer.get('neutral_follow'):
        u,z=(h[t] for t in offer['pair']);outcome='neither' if u is None and z is None else 'second_only' if u is None else 'first_only' if z is None else 'ordered' if u<z else 'reverse' if u>z else 'tie'
        offers[a][outcome]+=1
  collateral={a:[k for k in range(25) if k//5!=k%5 and k not in (i,j) and (frozen[a]['alpha'][k]>frozen[a]['beta'][k])!=(initial[a]['alpha'][k]>initial[a]['beta'][k])] for a in arms}
  equal_hits={pair:all(r['arms'][pair.split('-')[0]]['first_hit_steps']==r['arms'][pair.split('-')[1]]['first_hit_steps'] for r in evaluation) for pair in ('E-F','G-GF')}
  equal_signatures={pair:signature5(frozen[pair.split('-')[0]])==signature5(frozen[pair.split('-')[1]]) for pair in ('E-F','G-GF')}
  row={'prior':prior,'controller':controller,'stream':stream,'R':{a:mean(R[a]) for a in arms},'repair':{a:status(frozen[a]) for a in arms},'G_minus_E':mean([g-e for g,e in zip(R['G'],R['E'])]),'G_minus_N':mean([g-n for g,n in zip(R['G'],R['N'])]),'F_minus_E':mean([g-e for g,e in zip(R['F'],R['E'])]),'GF_minus_G':mean([g-e for g,e in zip(R['GF'],R['G'])]),'actions':actions,'neutral_offers':{a:dict(v) for a,v in offers.items()},'ordinary_first_targets':dict(ordinarytargets),'no_second_selection':dict(no_second),'ordered_focal':dict(ordered),'first_full_world':firstfull,'relapses':relapses,'collateral_indices':collateral,'identical_first_hits_frozen':equal_hits}
  row['independently_rebuilt_all31_mask_signature_equal']=equal_signatures
  declared=next(c for c in summary['chains'] if c['prior']==prior and c['controller']==controller and c['stream']==stream)
  assert all(abs(row['R'][a]-declared['arms'][a]['mean_R'])<1e-12 and row['repair'][a]==declared['arms'][a]['frozen_repair'] for a in arms)
  chains.append(row)
 assert len(chains)==32
 aggregate={}
 for prior in ('P1','P2'):
  cc=[c for c in chains if c['prior']==prior];wins=collections.Counter('win' if c['G_minus_E']>1e-12 else 'loss' if c['G_minus_E']< -1e-12 else 'tie' for c in cc)
  aggregate[prior]={'R':{a:mean([c['R'][a] for c in cc]) for a in arms},'repair':{a:dict(collections.Counter(c['repair'][a] for c in cc)) for a in arms},'G_minus_E_signs':dict(wins),'G_minus_E_per_controller':{str(k):mean([c['G_minus_E'] for c in cc if c['controller']==k]) for k in sorted({c['controller'] for c in cc})},'ordinary_first_targets':dict(sum((collections.Counter(c['ordinary_first_targets']) for c in cc),collections.Counter())),'no_second_selection':dict(sum((collections.Counter(c['no_second_selection']) for c in cc),collections.Counter())),'ordered_focal':dict(sum((collections.Counter(c['ordered_focal']) for c in cc),collections.Counter())),'actions':{a:{phase:sum(c['actions'][a][phase] for c in cc) for phase in ('acquisition','frozen')} for a in arms},'neutral_offers':{a:dict(sum((collections.Counter(c['neutral_offers'][a]) for c in cc),collections.Counter())) for a in arms}}
 return {'chains':chains,'aggregate':aggregate,'units':{'independent_original_controllers':4,'blocks_per_fixture':16,'distinct_holdouts_per_fixture':400,'reused_across_controllers':True,'world_records_acquisition':1280,'world_records_frozen':3200,'exclusions':0}}

if __name__=='__main__':
 started=time.perf_counter();result={'scope':'targeted raw numeric/mechanism backcheck, not new environment/audit rerun','native_blind_initial':initial_native(),'legacy_native':native(),'individual_stable':individual(),'individual_original':individual(EXP/'deepseek_flash/native'),'adaptive':adaptive()}
 result['seconds']=time.perf_counter()-started
 path=Path(__file__).with_name('native_adaptive.json');path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
 print(json.dumps({'output':str(path),'seconds':result['seconds'],'stable_native_actions':sum(c['acquisition_actions']+c['frozen_actions'] for panel in ('stable_mean','stable_second_family') for c in result['legacy_native'][panel]['cells']),'individual_chains':result['individual_stable']['chains'],'adaptive_chains':len(result['adaptive']['chains'])}))
