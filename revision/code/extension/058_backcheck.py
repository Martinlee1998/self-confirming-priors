"""Independent numerical backcheck, stdlib only; no study/auditor imports."""
from collections import defaultdict, Counter
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
T = 'ABCDE'
METRICS = tuple(T) + ('R','Q','D','E','full','native_return')
METRICS = tuple(dict.fromkeys(METRICS))
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def mean(xs): return math.fsum(xs)/len(xs) if xs else None
def outcome(ar):
    hit = ar['first_hit_steps']
    mask = {t:int(hit[t] is not None) for t in T}
    depth = 0
    for t in T:
        if not mask[t]: break
        depth += 1
    v = dict(mask, R=depth/5, Q=sum(mask.values())/5,
             full=int(all(mask.values())), native_return=float(ar['native_return']))
    for k in ('R','Q'):
        assert abs(v[k]-ar[k]) < 1e-12
    assert v['full'] == ar['full_chain'] and v['E'] == ar['E_hit']
    assert all(bool(ar['final_achievements'][t]) == bool(mask[t]) for t in T)
    assert math.isfinite(v['native_return'])
    return v

def repair(graph, prior):
    a,b = graph['alpha'], graph['beta']
    source,target = ('A','B') if prior == 'P1' else ('B','C')
    i,j = T.index(source)*5+T.index(target),T.index(target)*5+T.index(source)
    good = a[i]/(a[i]+b[i]) > .5
    bad = a[j]/(a[j]+b[j]) > .5
    correct = sum((a[k]/(a[k]+b[k])>.5) == (x<y)
                  for k,(x,y) in enumerate((x,y) for x in T for y in T) if x!=y)
    return {'focal_class':'full' if good and not bad else 'partial' if good or not bad else 'none',
            'focal_q':[a[i]/(a[i]+b[i]),a[j]/(a[j]+b[j])],
            'canonical_strict_active_edges_matched_of20':correct}

def analyze_chain_bank(name, root, style):
    # Each value is keyed by raw world, preserving pairing rather than flattening rows.
    cells = {}; exclusions = []; source_paths = []
    if style == 'census':
        for course_dir in sorted(root.iterdir()):
            if not course_dir.is_dir(): continue
            course,seed = course_dir.name.rsplit('_',1)
            for prior_dir in sorted(course_dir.iterdir()):
                for stream_dir in sorted(prior_dir.glob('stream_*')):
                    key=(int(seed),course,prior_dir.name,int(stream_dir.name[-1]))
                    files=sorted((stream_dir/'frozen').glob('world_*.json'))
                    cells[key]=(files,stream_dir,'frozen')
    else:
        for folder in sorted(root.iterdir()):
            if not folder.is_dir():continue
            bits=folder.name.split('_')
            if len(bits)!=(4 if style=='strong' else 3):continue
            if style=='strong':seed,course,prior,stream=bits
            else:seed,prior,stream=bits;course='coverage'
            cells[(int(seed),course,prior,int(stream))]=(sorted(folder.glob('eval_*.json')),folder,'eval')
    rows={}; summaries=[]; repairs=[]; raw_worlds=0
    for key,(files,folder,phase) in sorted(cells.items()):
        arm_rows=defaultdict(dict)
        for p in files:
            raw_worlds+=1;r=read(p)
            if r.get('eligible') is False:
                exclusions.append({'cell':list(key),'world':r['world'],'reason':r.get('common_exclusion')});continue
            for arm,ar in r['arms'].items():
                assert r['world'] not in arm_rows[arm]
                arm_rows[arm][r['world']]=outcome(ar)
        assert arm_rows and len({tuple(sorted(x)) for x in arm_rows.values()})==1
        for arm,worlds in arm_rows.items():
            rows[key+(arm,)]=worlds
            summaries.append({'cell':list(key),'arm':arm,'n':len(worlds),
                'mean':{m:mean([v[m] for v in worlds.values()]) for m in METRICS},
                'hits':{m:sum(v[m] for v in worlds.values()) for m in tuple(T)+('full',)}})
        acq_files=sorted((folder/'acquisition').glob('world_*.json')) if style=='census' else sorted(folder.glob('acq_*.json'))
        last=read(acq_files[-1]);graphs=last['graphs_after'] if style=='census' else last['after']
        for arm,g in graphs.items():repairs.append({'cell':list(key),'arm':arm,**repair(g,key[2])})
    contrasts=[]; upper=[]
    for key in sorted(cells):
        arms=[k[-1] for k in rows if k[:-1]==key]
        es='ES' if 'ES' in arms else 'legacy_ES';wrong='F' if 'F' in arms else 'fixed_wrong'
        for left,right in [(es,'N'),('N',wrong),(es,wrong),('N','O'),(es,'O')]+([('G','N'),('G','O')] if 'G' in arms else []):
            a,b=rows[key+(left,)],rows[key+(right,)];assert set(a)==set(b)
            ds={m:{w:a[w][m]-b[w][m] for w in a} for m in METRICS}
            contrasts.append({'cell':list(key),'contrast':left+'-'+right,'n':len(a),
                'mean':{m:mean(list(v.values())) for m,v in ds.items()},
                'R_positive_worlds':[w for w,d in ds['R'].items() if d>1e-12],
                'R_negative_worlds':[w for w,d in ds['R'].items() if d< -1e-12],
                'full_positive_worlds':[w for w,d in ds['full'].items() if d>0],
                'full_negative_worlds':[w for w,d in ds['full'].items() if d<0]})
        for arm in arms:
            if arm=='O':continue
            a,b=rows[key+(arm,)],rows[key+('O',)]
            wins=[w for w in a if a[w]['R']>b[w]['R']+1e-12]
            if wins:upper.append({'cell':list(key),'arm':arm,'R_exceeds_O_worlds':wins,
                                  'mean_R_minus_O':mean([a[w]['R']-b[w]['R'] for w in a])})
    # Equal-stream, never pooled by unequal n; report both to expose weighting differences.
    aggregates=[]
    for seed,course,prior,arm in sorted({(k[0],k[1],k[2],k[4]) for k in rows}):
        a,b=rows[(seed,course,prior,0,arm)],rows[(seed,course,prior,1,arm)]
        aggregates.append({'seed':seed,'course':course,'prior':prior,'arm':arm,'n_by_stream':[len(a),len(b)],
            'equal_stream_mean':{m:mean([mean([v[m] for v in a.values()]),mean([v[m] for v in b.values()])]) for m in METRICS},
            'pooled_mean':{m:mean([v[m] for v in list(a.values())+list(b.values())]) for m in METRICS},
            'hits':{m:sum(v[m] for v in list(a.values())+list(b.values())) for m in tuple(T)+('full',)}})
    course=[]
    if all(k[1] in ('ABCDE','BACDE') for k in cells):
        for seed,prior,stream,arm in sorted({(k[0],k[2],k[3],k[4]) for k in rows}):
            a,b=rows[(seed,'BACDE',prior,stream,arm)],rows[(seed,'ABCDE',prior,stream,arm)]
            assert set(a)==set(b)
            course.append({'seed':seed,'prior':prior,'stream':stream,'arm':arm,'n':len(a),
                'mean_BACDE_minus_ABCDE':{m:mean([a[w][m]-b[w][m] for w in a]) for m in METRICS},
                'binary_pairs':{m:{label:[w for w in a if bool(a[w][m])==x and bool(b[w][m])==y]
                                  for label,x,y in [('BACDE_only',True,False),('ABCDE_only',False,True),('both',True,True),('neither',False,False)]}
                                for m in ('D','E','full')}})
    return {'raw_evaluation_world_records':raw_worlds,'eligible_episode_rows':sum(len(v) for v in rows.values()),
            'strata':summaries,'equal_stream_aggregates':aggregates,'paired_arm_contrasts':contrasts,
            'paired_course_contrasts':course,'repair':repairs,'O_not_empirical_upper_bound':upper,
            'excluded_raw_records':exclusions},rows

def teacher_bank(root):
    values=defaultdict(dict)
    for p in sorted(root.glob('world_*.json')):
        r=read(p);assert not r['common_exclusion']
        for arm,ar in r['checkpoint_arms'].items(): values[arm][r['world']]=outcome(ar)
    return {'arms':{arm:{'n':len(ws),'hits':{m:sum(v[m] for v in ws.values()) for m in tuple(T)+('full',)},
                   'mean':{m:mean([v[m] for v in ws.values()]) for m in METRICS}} for arm,ws in values.items()},
            'paired':{str(seed):{m:{label:[w for w in values[f'{seed}_{roles[0]}']
                    if bool(values[f'{seed}_{roles[0]}'][w][m])==x and bool(values[f'{seed}_{roles[1]}'][w][m])==y]
                    for label,x,y in [('new_only',True,False),('old_only',False,True),('both',True,True),('neither',False,False)]}
                    for m in ('D','E','full')} for seed in (29001101,29001102)
                for roles in [('extended','reference') if 'coverage' in str(root) else ('strong','shadow')]}}

def compare_admitted_claims(out):
    """Explicit numerical claims transcribed from the six director gates, not used as data."""
    checks=[]
    def check(label, actual, expected, tolerance=1e-9):
        ok=abs(actual-expected)<=tolerance if isinstance(actual,(float,int)) else actual==expected
        checks.append({'claim':label,'actual_from_raw':actual,'admitted_value':expected,'matches':ok})
        if not ok:out['confirmed_errors'].append(checks[-1])
    p=out['panels']
    # Sixteen PPO64 R means in gate order ABCDE seed1/2, BACDE seed1/2, P1/P2 streams.
    expected=[[.512,0,0,0],[.527273,0,0,0],[.528,.2,.2,.362],[.514,.2,.2,.2],
              [.524,0,0,0],[.527273,0,0,0],[.532,.2,.2,.346],[.520,.2,.2,.356],
              [.204,0,0,0],[.2,0,0,0],[.202,.2,.2,.2],[.208,.2,.2,.2],
              [.378,.4,.378,.378],[.343434,.371717,.343434,.343434],
              [.386,.206,.206,.206],[.356,.2,.2,.2]]
    keys=[(s,c,prior,stream) for c in ('ABCDE','BACDE') for s in (2026111801,2026111802)
          for prior in ('P1','P2') for stream in (0,1)]
    for key,values in zip(keys,expected):
        for arm,e in zip(('O','F','N','ES'),values):
            r=next(x for x in p['independent64']['strata'] if tuple(x['cell'])==key and x['arm']==arm)
            check(f'PPO64 {key} {arm} R',r['mean']['R'],e,5.1e-7)
    for panel,arm,expected_classes in [('independent64','N',{'full':2,'none':14}),('independent64','ES',{'full':2,'partial':3,'none':11}),
               ('strong_course','N',{'full':4,'none':12}),('strong_course','legacy_ES',{'full':4,'none':12}),
               ('strong_course','G',{'full':8,'none':8}),('competent','G',{'full':1,'partial':1,'none':6})]:
        check(f'{panel} {arm} repair classes',dict(Counter(r['focal_class'] for r in p[panel]['repair'] if r['arm']==arm)),expected_classes)
    for panel,arm,e in [('independent64','O',4),('strong_course','O',252),('competent','O',178),('competent','G',33)]:
        check(f'{panel} {arm} total E',sum(r['hits']['E'] for r in p[panel]['strata'] if r['arm']==arm),e)
    for panel in ('independent64','first_demo','strong_course','competent'):
        check(f'{panel} E and full actually coincide',all(r['hits']['E']==r['hits']['full'] for r in p[panel]['strata']),True)
        check(f'{panel} R and Q actually coincide',all(abs(r['mean']['R']-r['mean']['Q'])<1e-12 for r in p[panel]['strata']),True)
    for panel,contrast,positive in [('independent64','ES-N',[.162,.146,.156]),('strong_course','legacy_ES-N',[]),
                                  ('strong_course','G-N',[.414,.400,.366,.384]),('competent','legacy_ES-N',[]),
                                  ('competent','G-N',[.278,.556])]:
        got=[round(r['mean']['R'],9) for r in p[panel]['paired_arm_contrasts'] if r['contrast']==contrast and abs(r['mean']['R'])>1e-12]
        check(f'{panel} nonzero {contrast} R',got,positive)
    for seed,e,d in [(29001101,1,14),(29001102,0,9)]:
        check(f'teacher label {seed} strong E',p['teacher_label']['arms'][f'{seed}_strong']['hits']['E'],e)
        check(f'teacher label {seed} strong D',p['teacher_label']['arms'][f'{seed}_strong']['hits']['D'],d)
        check(f'teacher label {seed} shadow E',p['teacher_label']['arms'][f'{seed}_shadow']['hits']['E'],0)
    for seed,refe,d,refd in [(29001101,1,38,16),(29001102,0,45,14)]:
        for role,e,dd in [('extended',13,d),('reference',refe,refd)]:
            check(f'coverage {seed} {role} E',p['teacher_coverage']['arms'][f'{seed}_{role}']['hits']['E'],e)
            check(f'coverage {seed} {role} D',p['teacher_coverage']['arms'][f'{seed}_{role}']['hits']['D'],dd)
    # Strong and competent director tables explicitly use pooled streams, not equal-stream means.
    strong_expect={(29001101,'ABCDE','P1'):[.7427,0,0,0,52],(29001102,'ABCDE','P1'):[.7739,.0040,.0040,.0040,55],
       (29001101,'BACDE','P1'):[.5940,.6804,.5940,.5940,23],(29001102,'BACDE','P1'):[.5698,.6452,.5698,.5698,9],
       (29001101,'ABCDE','P2'):[.735,.2,.2,.2,43],(29001102,'ABCDE','P2'):[.760,.198,.198,.198,46],
       (29001101,'BACDE','P2'):[.607,.2,.2,.607,17],(29001102,'BACDE','P2'):[.575,.2,.2,.575,7]}
    for key,values in strong_expect.items():
        for arm,e in zip(('O','fixed_wrong','N','G'),values[:4]):
            a=next(a for a in p['strong_course']['equal_stream_aggregates'] if (a['seed'],a['course'],a['prior'],a['arm'])==key+(arm,))
            check(f'strong pooled {key} {arm}',a['pooled_mean']['R'],e,5.1e-5)
    for seed,course,prior,o,f in [(29001101,'ABCDE','P1',.169,.007),(29001101,'ABCDE','P2',.179,.182),
       (29001101,'BACDE','P1',.168,.005),(29001101,'BACDE','P2',.183,.184),
       (29001102,'ABCDE','P1',.157,.001),(29001102,'ABCDE','P2',.166,.170),
       (29001102,'BACDE','P1',.177,.003),(29001102,'BACDE','P2',.178,.177)]:
        for arm,e in [('O',o),('F',f),('N',f),('ES',f)]:
            a=next(a for a in p['first_demo']['equal_stream_aggregates'] if (a['seed'],a['course'],a['prior'],a['arm'])==(seed,course,prior,arm))
            check(f'first-demo {seed} {course} {prior} {arm}',a['equal_stream_mean']['R'],e)
    for seed,prior,o,n,g in [(29001101,'P1',.74472,0,0),(29001102,'P1',.74271,0,0),
                           (29001101,'P2',.738,.198,.337),(29001102,'P2',.760,.199,.477)]:
        for arm,e in [('O',o),('N',n),('G',g)]:
            a=next(a for a in p['competent']['equal_stream_aggregates'] if (a['seed'],a['prior'],a['arm'])==(seed,prior,arm))
            check(f'competent pooled {seed} {prior} {arm}',a['pooled_mean']['R'],e,5.1e-6)
    out['claim_checks']=checks
    out['recomputed_agreements']=[{'check_count':len(checks),'passed':sum(x['matches'] for x in checks),
                                  'all_first_hit_derived_R_Q_D_E_full_match_raw':True}]

def teacher_exposure():
    result={}
    for course,folder in [('BACDE','strong_course'),('ABCDE','teacher_coverage_extension')]:
        worlds=[read(p) for p in sorted((ROOT/'experiments'/folder/'data').glob('world_*.json'))]
        assert [w['seed'] for w in worlds]==list(range(31600000,31600512))
        result[course]={'maps':len(worlds),'real_rows':sum(w['teacher_actions'] for w in worlds),
            'charged_actions':sum(w['total_native_actions_charged'] for w in worlds),
            'E_maps':sum('E' in w['first_hit_steps'] for w in worlds),
            'goals_begin':Counter(tuple(g['target'] for g in w['goals']) for w in worlds),
            'A_incidental_under_B_maps':sum(any('A' in e['first_hit_targets'] and e['requested']=='B' for e in w['events']) for w in worlds),
            'later_A_already_achieved_maps':sum(any(g['target']=='A' and g['achieved_before_request'] for g in w['goals']) for w in worlds),
            'later_A_new_increment_maps':sum(any(g['target']=='A' and g['achieved_before_request'] and g['new_increment_under_this_request'] for g in w['goals']) for w in worlds)}
        result[course]['goals_begin']={''.join(k):v for k,v in result[course]['goals_begin'].items()}
    return result

def weak_teacher_exposure():
    out={}
    for course in ('ABCDE','BACDE'):
        files=sorted((ROOT/'experiments/from_first_demo/audit').glob(course+'_*.json'))
        assert len(files)==8
        audits=[read(p) for p in files]
        counts=Counter(t for a in audits for e in a['events'] for t in e['hits'])
        out[course]={'worlds':[a['world'] for a in audits],
            'actual_actions':sum(a['actions'] for a in audits),
            'resets':sum(a['resets'] for a in audits),
            'recorded_increments':{t:counts[t] for t in T},
            'request_opportunities_per_target':sum(a['per_target_actions'] for a in audits),
            'meaning':'Sparse increment events, not independent episodes or proof of never-achieved state.'}
    assert out['ABCDE']['worlds']==out['BACDE']['worlds']
    return out

def main():
    base=ROOT/'verification/controller_census/extracted'
    setups={
      'independent64':(base/'independent_ppo_0064/neucom_20261118_independent/primary_measurement/ppo_0064','census'),
      'first_demo':(base/'first-demo_final_bc/neucom_20261118_from_first_demo/primary_measurement/final_bc','census'),
      'strong_course':(ROOT/'experiments/strong_course/server_completed_20261118/revision_neucom_20261118_extension/experiments/strong_course/formal','strong'),
      'competent':(ROOT/'experiments/competent_repair/formal','competent')}
    out={'method':'All frozen raw first_hit_steps independently converted to A-E/R/Q/D/E/full; native_return read from raw, no per-step reward stream available. No old summarizer imports, hashes, models, Env or 512 access.',
         'panels':{},'confirmed_errors':[],'evidence_to_check':[],'recomputed_agreements':[]}
    for name,(path,style) in setups.items():
        out['panels'][name],_=analyze_chain_bank(name,path,style)
    out['panels']['teacher_label']=teacher_bank(ROOT/'experiments/teacher_label_panel/O_evaluation')
    out['panels']['teacher_coverage']=teacher_bank(ROOT/'experiments/teacher_coverage_extension/O_evaluation')
    compare_admitted_claims(out)
    out['actual_teacher_course_exposure']=teacher_exposure()
    out['first_demo_actual_teacher_exposure']=weak_teacher_exposure()
    out['evidence_to_check']=[{
       'claim':'Historical policies trained on canonical target order',
       'specific_evidence':'teacher_catalog.py:233-278,340-341 produces mechanical_base_option from exact4 plus prerequisite prefix; BC _build_catalog retains mixed attempts.',
       'disposition':'If this is intended to mean every BC row comes from a natural ABCDE full rollout, that reading is wrong. Canonical later scheduler/order itself is not disproved.'},
       {'claim':'PPO64 BACDE1801/P1 increases native return with unchanged R=0',
        'specific_evidence':'Course contrasts BACDE-ABCDE F/N/ES returns +1.49/+1.393939; N-F is exactly zero. O course return instead declines.',
        'disposition':'Explicitly name comparator; this is not a natural-repair or ES gain.'}]
    out['method_findings']={
       'O_is_not_upper_bound':'Raw paired violations retained in O_not_empirical_upper_bound; correct graph is not a policy-optimal oracle.',
       'initialization_units':{'independent64':2,'other_panels_reused_seed_ids':[29001101,29001102],
                              'competent_reuses_coverage_weights':True,'strong_ABCDE_reuses_coverage_weights':True},
       'historical_BC_is_mixed_catalogue':{'source':'experiments/alpagd_rl/formal_20260810/pc3_v10_real_integration/teacher_catalog.py:233-278,340-341; four_controller_bc_pilot.py:239-263',
          'meaning':'full_chain plus target-specific mechanical prerequisite prefixes. A blanket claim that all BC demonstrations are natural ABCDE full trajectories is false.'},
       'course_definitions':{'independent64':'shared canonical/mixed BC then changed skip-achieved frontier priority in DAgger/PPO',
                             'strong_course':'Full22 BACDE actual requests; A is achieved during B, later explicit A request repeated'},
       'full_endpoint':'all five registered A-E first hits, not completion of all22 Crafter achievements',
       'map_banks':{'teacher_label_train':[31300000,31300063],'teacher_label_test':[31400000,31400031],
                    'coverage_and_strong_train':[31600000,31600511],'coverage_test':[31700000,31700063],
                    'competent_acq_base':31800000,'competent_test_base':31900000,
                    'strong_acq_base':32000000,'strong_test_base':32100000,
                    'first_demo_train':[29000000,29000007],'first_demo_acq_base':29100000,'first_demo_test_base':29200000,
                    'independent64_acq_base':25500000,'independent64_test_base':25700000,
                    'offset_for_P2_and_stream':'+10000*I(P2)+1000*stream; these banks disjoint within panel'},
       'native_return_reconstruction':'Only aggregate recorded raw native_return, no per-step reward trace to independently sum.',
       'equal_stream_vs_pooled':'Both computed. Strong/competent gates explicitly describe pooled tables; PPO64 contrasts use equal streams; unequal 99/100 is not silently treated as equal.'}
    (HERE/'numerical_backcheck.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'panels':list(out['panels']),'episode_rows':{k:v.get('eligible_episode_rows') for k,v in out['panels'].items()},'raw_metric_validation':'PASS'}))

if __name__=='__main__':main()
