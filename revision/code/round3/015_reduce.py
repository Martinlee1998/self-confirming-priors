"""Standard-library-only completeness, mechanism and matched contrasts reducer."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product, combinations
from pathlib import Path
from statistics import fmean
from copy import deepcopy
import json
import math

T = 'ABCDE'
ACQ = ('N', 'ES', 'Random', 'Uncertainty', 'DI', 'G', 'U')
EVAL = (*ACQ, 'SEA-A')
PROBES = set(ACQ) - {'N', 'U'}
PRIORS = ('P1', 'P2')
STREAMS = (301, 302)
CONTROLLERS = tuple(range(2026081911, 2026081915))


def j(path):
    return json.loads(path.read_text(encoding='utf8'))


def p(g, a, b):
    i = T.index(a)*5+T.index(b)
    return g['alpha'][i]/(g['alpha'][i]+g['beta'][i])


def ordinary(g, missing):
    if not missing:
        return ()
    eligible=tuple(b for b in missing if not any(p(g,a,b)>.5 for a in missing if a!=b))
    if eligible:
        return eligible
    penalty = {b:sum(p(g,a,b) for a in missing if a!=b) for b in missing}
    low = min(penalty.values())
    return tuple(b for b in missing if math.isclose(penalty[b],low,abs_tol=1e-12))


def signature(g):
    output = []
    for bits in product((False, True), repeat=5):
        if all(bits):
            continue
        missing = [x for x,b in zip(T,bits) if not b]
        eligible = ordinary(g,missing)
        output.append([round(1/len(eligible),12) if c in eligible else 0. for c in T])
    return output


def to_GO(sig):
    """Provider-distribution distance, not a behavioral estimate or two-edge status."""
    masks=[bits for bits in product((False,True),repeat=5) if not all(bits)]
    reachable=[(True,)*i+(False,)*(5-i) for i in range(5)]
    ideal=[[float(i==mask.index(False)) for i in range(5)] for mask in masks]
    distances=[0.5*sum(abs(x-y) for x,y in zip(a,b)) for a,b in zip(sig,ideal)]
    assert len(distances)==31
    d5=[d for mask,d in zip(masks,distances) if mask in reachable]
    assert len(d5)==5
    same31=sum(x==0. for x in distances)
    same5=sum(x==0. for x in d5)
    return dict(TV31=fmean(distances), TV_reachable5=fmean(d5), matching_masks31=same31, matching_reachable_masks5=same5,
                equivalent_GO_all31=same31==31, equivalent_GO_reachable5=same5==5)


def repair(g, prior):
    a, b = ('A','B') if prior=='P1' else ('B','C')
    correction = [p(g,a,b)>.5,p(g,b,a)<=.5]
    return dict(status=['none','partial','full'][sum(correction)], probabilities=[p(g,a,b),p(g,b,a)])


def update_check(before,after,lane):
    h = lane['first_hit_steps']
    ordered = {(a,b) for a in T for b in T if h[a] is not None and h[b] is not None and h[a]<h[b]}
    for i,(a,b) in enumerate(product(T,repeat=2)):
        assert after['alpha'][i] == before['alpha'][i] + int((a,b) in ordered)
        assert after['beta'][i] == before['beta'][i] + int((b,a) in ordered)
    assert not any(after['pending_positive']) and not any(after['pending_counter'])
    assert after['first_hit_count'] == before['first_hit_count'] + len(lane['first_hit_order'])
    assert after['update_count'] == before['update_count'] + len(lane['updates'])
    assert sum(u['observations'] for u in lane['updates']) == 2*len(ordered)
    assert all(u['update_count']==before['update_count']+i+1 and u['mutable'] for i,u in enumerate(lane['updates']))
    assert lane['updates'][-1]['step']==lane['step_count']
    assert lane['updates'][-1]['reason']==('nonterminal_end' if lane['stop_reason'] in ('HORIZON','ALL_TARGETS_COMPLETE') else 'terminal')
    assert all(x['reason']=='window' for x in lane['updates'][:-1])


def assert_lane(lane,arm,phase):
    h = lane['first_hit_steps']
    n = lane['step_count']
    assert 1<=n<=10000 and sum(lane['target_action_counts'].values())==n and lane['optimizer_steps']==0
    hits = sorted([k for k in T if h[k] is not None], key=lambda k:(h[k],k))
    assert lane['first_hit_order']==hits and all(1<=h[k]<=n for k in hits)
    assert lane['final_achievements']=={k:k in hits for k in T}
    depth = next((i for i,k in enumerate(T) if k not in hits),5)
    assert (lane['R'], lane['Q'], lane['E_hit'],lane['full_chain']) == (depth/5,len(hits)/5,'E' in hits,depth==5)
    decisions = lane['decisions']
    assert decisions[0][0]==0 and decisions[0][1]=='00000'
    spent = Counter()
    for i,(step,mask,target,pair) in enumerate(decisions):
        assert mask==''.join('1' if h[k] is not None and h[k]<=step else '0' for k in T)
        assert target is None if mask=='11111' else target in T and mask[T.index(target)]=='0'
        end = decisions[i+1][0] if i+1<len(decisions) else n
        assert 0<=end-step<=1000
        if i+1 < len(decisions):
            assert end-step==1000 or h[target]==end
        if target is not None:
            spent[target]+=end-step
        assert (target is None) == (mask=='11111')
        if arm=='G' and i==0:
            assert pair is None
    assert all(spent[k]==lane['target_action_counts'][k] for k in T)
    challenges = lane['challenges']
    assert len(challenges)<=3 and len({c['mask'] for c in challenges})==len({c['pair_key'] for c in challenges})==len(challenges)
    assert len([d for d in decisions if d[3] is not None])==len(challenges)
    if phase=='eval' or arm not in PROBES:
        assert not challenges
    if phase=='eval' or arm=='U':
        assert not lane['updates']
    for c in challenges:
        target, blocker = c['pair']
        assert c['evidence_edge'] == c['pair'] and c['pair_key']=='|'.join(sorted(c['pair']))
        assert decisions[c['selection_index']]==[c['step'],c['mask'],target,c['pair_key']]
        assert c['first_hit']==(h[target] is not None or h[blocker] is not None)
        ordered=h[target] is not None and h[blocker] is not None and h[target]<h[blocker]
        assert c['ordered_pair_yield']==ordered
        assert c['crossed_half']==(c['evidence_edge_probability_before']<.5<=c['evidence_edge_probability_after'])
        if arm in ('Random','Uncertainty','DI'):
            assert c['pair_key'] in c['candidate_pair_keys'] and c['frontier_size']==len(c['candidate_pair_keys'])


def check_selector(g, history, lane, arm, phase, world):
    challenges={c['selection_index']:c for c in lane['challenges']}
    used_masks,used_pairs=set(),set()
    hits = lane['first_hit_steps']
    for selection,(step,mask,target,pair) in enumerate(lane['decisions']):
        flushed = max([x['step'] for x in lane['updates'] if x['reason']=='window' and x['step']<=step], default=0)
        current = deepcopy(g) if flushed else g
        if flushed:
            for i,(a,b) in enumerate(product(T,repeat=2)):
                x,y=hits[a],hits[b]
                if x is not None and y is not None and max(x,y)<=flushed:
                    current['alpha'][i]+=x<y
                    current['beta'][i]+=y<x
        missing=[k for k,b in zip(T,mask) if b=='0']
        eligible=ordinary(current,missing)
        candidates=[]
        if (phase=='acq' and arm in PROBES and (arm!='G' or selection>0)
                and mask not in used_masks and len(used_pairs)<3):
            for b in missing:
                blockers=[a for a in missing if a!=b and p(current,a,b)>.5]
                if arm in ('ES','G') and len(blockers)!=1:
                    continue
                for a in blockers:
                    key='|'.join(sorted((a,b)))
                    h=history.get(key,{})
                    if a not in eligible or key in used_pairs or h.get('retired') or h.get('cooldown_until_world',0)>=world:
                        continue
                    candidates.append((key,b,a))
        assert bool(candidates)==(pair is not None)
        if not candidates:
            assert target in eligible if missing else target is None
            continue
        challenge=challenges[selection]
        key,b,a=pair,*challenge['pair']
        assert (key,b,a) in candidates and b==target
        evidence=p(current,b,a)
        assert challenge['evidence_edge_probability_before']==evidence
        scored = []
        if arm in ('DI','ES','G'):
            for _, dest, src in candidates:
                cf=deepcopy(current)
                i=T.index(src)*5+T.index(dest)
                cf['alpha'][i],cf['beta'][i]=1.,9.
                after=ordinary(cf,missing)
                scored.append(.5*sum(abs((1/len(eligible) if k in eligible else 0.)-
                                          (1/len(after) if k in after else 0.)) for k in T))
        elif arm=='Uncertainty':
            for _,dest,src in candidates:
                v=p(current,dest,src)
                scored.append(-v*math.log(v)-(1-v)*math.log(1-v) if 0<v<1 else 0.)
        if arm in ('Random','Uncertainty','DI'):
            keys=sorted(x[0] for x in candidates)
            assert challenge['candidate_pair_keys']==keys
            assert challenge['selected_evidence_edge_probability']==evidence
        if scored:
            score=challenge['decision_impact'] if arm in ('ES','G') else challenge['selected_selector_score']
            assert math.isclose(score,max(scored),abs_tol=1e-12)
            assert math.isclose(score,scored[candidates.index((key,b,a))],abs_tol=1e-12)
        else:
            index=int(challenge['selected_selector_score'])
            assert 0<=index<len(keys) and keys[index]==key
        used_masks.add(mask)
        used_pairs.add(pair)


def history_check(history, lane, before,after,world):
    moved = signature(before) != signature(after)
    for ch in lane['challenges']:
        a,b = ch['pair']
        assert ch['provider_moved']==moved and ch['evidence_edge_probability_after']==p(after,a,b)
        rec = history.setdefault(ch['pair_key'],dict(pair=ch['pair'],attempts=0,first_hit_yield=0,
            discriminating_yield=0,consecutive_zero_yield=0,cooldown_until_world=0,retired=False))
        assert not rec['retired'] and rec['cooldown_until_world']<world
        ordered = ch['ordered_pair_yield']
        rec['attempts']+=1
        rec['first_hit_yield']+=ch['first_hit']
        rec['discriminating_yield']+=ordered
        rec['consecutive_zero_yield'] = 0 if ordered else rec['consecutive_zero_yield']+1
        if rec['consecutive_zero_yield']==3:
            rec['consecutive_zero_yield']=0
            rec['cooldown_until_world']=world+3
        if moved and ordered and ch['crossed_half']:
            rec['retired']=True


def sea_check(g, orders):
    x = Counter()
    for order in orders:
        x.update(combinations(order,2))
    assert g['arm']=='D' and g['update_count']==0 and g['first_hit_count']==sum(map(len,orders))
    assert not any(g['pending_positive']) and not any(g['pending_counter'])
    for i,(a,b) in enumerate(product(T,repeat=2)):
        assert g['alpha'][i]==1+x[a,b] and g['beta'][i]==1+x[b,a]
    return sum(x.values())


def check_bank(root, smoke):
    grid = {}
    ids = set()
    for row in j(root/'native_bank.json'):
        prior,stream,phase=row['prior'],row['stream'],row['phase']
        start=(33990001 if smoke else 33000001)+(100000 if prior=='P2' else 0)
        start += (stream-301)*1000+(200 if phase=='eval' else 0)
        n = 2 if smoke else 40 if phase=='acq' else 100
        accepted = [r['world'] for r in row['eligible']]
        excluded = [r['world'] for r in row['excluded']]
        assert row['required']==len(accepted)==n and accepted==sorted(set(accepted))
        assert not set(accepted)&set(excluded) and not ids&set(accepted)
        assert sorted(accepted+excluded)==list(range(start,accepted[-1]+1)) and accepted[-1]<start+n+16
        assert all(r['reason'] in ('terminal_or_horizon','no_reachable_goal','PC-3 prefix continued after terminal',
                                  'PC-3 replay did not reach a live stepped handoff') for r in row['excluded'])
        assert all(0<len(r['prefix']) and len(r['digest'])==64 for r in row['eligible'])
        assert (prior,stream,phase) not in grid
        grid[prior,stream,phase]=row
        ids.update(accepted)
    assert set(grid)==set(product(PRIORS,STREAMS,('acq','eval')))
    return grid


def arm_summary(data, arms):
    def ordered_count(hits):
        return sum(hits[a] is not None and hits[b] is not None and hits[a]!=hits[b] for a,b in combinations(T,2))
    return {a:dict(mean={field:fmean(r['arms'][a][field] for r in data) for field in
                         ('R','Q','E_hit','full_chain','native_return','step_count')},
                   actions=sum(r['arms'][a]['step_count'] for r in data),
                   starts=len(data),prefix_actions=sum(r['prefix_size'] for r in data),
                   challenges=sum(len(r['arms'][a]['challenges']) for r in data),
                   ordered_challenge_yields=sum(c['ordered_pair_yield'] for r in data for c in r['arms'][a]['challenges']),
                   ordered_observations=sum(ordered_count(r['arms'][a]['first_hit_steps']) for r in data)) for a in arms}


def chain_result(root, grid, controller, prior, stream):
    croot = root/str(controller)
    folder = croot/f'{prior}_{stream}'
    model = j(croot/'model.json')
    freeze = j(folder/'freeze.json')
    histories = {a:{} for a in PROBES}
    previous = None
    data = {}
    for phase,arms in [('acq',ACQ),('eval',EVAL)]:
        entries = grid[prior,stream,phase]['eligible']
        assert {p.name for p in folder.glob(f'{phase}_*.json')}=={f'{phase}_{e["world"]}.json' for e in entries}
        data[phase] = []
        if phase=='eval':
            graphs = freeze['graphs']
            assert 'U' not in graphs and set(graphs)==set(EVAL)-{'U'}
            pair_obs = sea_check(graphs['SEA-A'],[r['arms']['N']['first_hit_order'] for r in data['acq']])
            assert {a:g for a,g in graphs.items() if a!='SEA-A'}==previous
            assert freeze['history']==histories and freeze['signatures']=={a:signature(g) for a,g in graphs.items()}
            previous = graphs
        for entry in entries:
            world=entry['world']
            row = j(folder/f'{phase}_{world}.json')
            assert row['schema']=='neucom-r3-common-bank-v1' and row['phase']==phase
            assert row['identity']==[prior,controller,stream,world] and row['model']==model
            assert row['prefix_size']==len(entry['prefix']) and row['start_digest']==entry['digest']
            assert set(row['arms'])==set(arms) and set(row['before'])==set(row['after'])==set(arms)-{'U'}
            if previous is None:
                assert list(row['before'].values()).count(row['before']['N'])==len(ACQ)-1
                ga = row['before']['N']
                assert ga['first_hit_count']==ga['update_count']==0 and repair(ga,prior)['status']=='none'
            else:
                assert row['before']==previous
            if phase=='eval':
                assert row['after']==row['before']
            for a,lane in row['arms'].items():
                assert_lane(lane,a,phase)
                if a!='U':
                    check_selector(row['before'][a],histories.get(a,{}),lane,a,phase,world)
                if phase=='acq' and a!='U':
                    update_check(row['before'][a],row['after'][a],lane)
                    if a in PROBES:
                        history_check(histories[a],lane,row['before'][a],row['after'][a],world)
            assert row['history']==histories
            previous=row['after']
            data[phase].append(row)
    evaluation = data['eval']
    return dict(controller=controller,prior=prior,stream=stream, model=model,
        acquisition=arm_summary(data['acq'],ACQ), evaluation=arm_summary(evaluation,EVAL),
        paired_R={f'{a}-{b}':fmean(r['arms'][a]['R']-r['arms'][b]['R'] for r in evaluation)
                  for a,b in product(EVAL,EVAL) if a!=b},
        counts=dict(acquisition=len(data['acq']),evaluation=len(evaluation)),
        repair={a:repair(g,prior) for a,g in graphs.items() if a!='SEA-A'},
        SEA_A_final_two_edge_agreement=repair(graphs['SEA-A'],prior), SEA_A_training_pair_observations=pair_obs,
        frozen_GO_distances={a:to_GO(s) for a,s in freeze['signatures'].items()})


def quantile(values,pct):
    n = (len(values)-1)*pct
    i,frac = int(n),n-int(n)
    return values[i]*(1-frac) + values[min(i+1,len(values)-1)]*frac


def summarize(chains,controllers):
    result={}
    for prior in PRIORS:
        rows=[c for c in chains if c['prior']==prior]
        grouped={c:[r for r in rows if r['controller']==c] for c in controllers}
        estimates={}
        for key in rows[0]['paired_R']:
            vals=[fmean(row['paired_R'][key] for row in grouped[c]) for c in controllers]
            draws=sorted(fmean(draw) for draw in product(vals, repeat=len(vals)))
            estimates[key]=dict(mean=fmean(vals),by_controller=dict(zip(controllers,vals)),
                exact_empirical_controller_bootstrap_95=[quantile(draws,.025),quantile(draws,.975)] if len(vals)==4 else None)
        result[prior]=dict(absolute_R={a:fmean(r['evaluation'][a]['mean']['R'] for r in rows) for a in EVAL},
            absolute_R_by_controller={c:{a:fmean(r['evaluation'][a]['mean']['R'] for r in grouped[c]) for a in EVAL} for c in controllers},
            repair={a:dict(Counter(r['repair'][a]['status'] for r in rows)) for a in ACQ if a!='U'},
            SEA_A_final_two_edge_agreement=dict(Counter(r['SEA_A_final_two_edge_agreement']['status'] for r in rows)),
            frozen_GO_distances={a:dict(TV31=fmean(r['frozen_GO_distances'][a]['TV31'] for r in rows),
                TV_reachable5=fmean(r['frozen_GO_distances'][a]['TV_reachable5'] for r in rows),
                equivalent_GO_all31_runs=sum(r['frozen_GO_distances'][a]['equivalent_GO_all31'] for r in rows),
                equivalent_GO_reachable5_runs=sum(r['frozen_GO_distances'][a]['equivalent_GO_reachable5'] for r in rows))
                for a in EVAL if a!='U'},
            mean_acquisition={a:{k:fmean(r['acquisition'][a]['mean'][k] for r in rows) for k in
                                 ('step_count','R','Q','E_hit','full_chain','native_return')} for a in ACQ},
            mean_evaluation={a:{k:fmean(r['evaluation'][a]['mean'][k] for r in rows) for k in
                                 ('step_count','R','Q','E_hit','full_chain','native_return')} for a in EVAL},
            paired_R=estimates)
    return result


def wall_telemetry(folder,actions):
    log=folder/'telemetry.jsonl'
    if not log.is_file():
        return {}
    rows=[json.loads(line) for line in log.read_text(encoding='utf8').splitlines()]
    assert rows[-1]['returncode']==0 and rows[-1]['elapsed']>0
    gpu=[r['gpu'] for r in rows if 'gpu' in r and 'utilization_pct' in r['gpu']]
    return dict(formal_wall_seconds=rows[-1]['elapsed'], real_actions_per_formal_wall_second=actions/rows[-1]['elapsed'],
        started_utc=rows[0]['utc'], finished_utc=rows[-1]['utc'],shared_gpu_samples=len(gpu),
        shared_gpu_mean_pct=fmean(x['utilization_pct'] for x in gpu) if gpu else None,
        shared_gpu_peak_pct=max((x['utilization_pct'] for x in gpu),default=None),
        shared_gpu_peak_mib=max((x['used_mib'] for x in gpu),default=None))


def main():
    parser = ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    controllers=CONTROLLERS[:1] if args.smoke else CONTROLLERS
    assert j(args.root/'passed.json')=={'status':'COMPLETE','smoke':args.smoke}
    grid=check_bank(args.root,args.smoke)
    chains=[chain_result(args.root,grid,c,p,s) for c,p,s in product(controllers,PRIORS,STREAMS)]
    assert len(set(r['model']['sha256'] for r in chains))==len(controllers)
    time_rows=[j(f) for c in controllers for f in (args.root/str(c)/'timing').glob('*.json')]
    actions=sum(r['environment_actions'] for r in time_rows)
    expected=sum(a['actions'] for r in chains for k in ('acquisition','evaluation') for a in r[k].values())
    assert actions==expected
    telemetry=wall_telemetry(args.root.parent,actions) if not args.smoke else {}
    peaks=[r['cuda_peak_allocated'] for r in time_rows if 'cuda_peak_allocated' in r]
    if peaks:
        telemetry['peak_cuda_allocated']=max(peaks)
    out=dict(verified=True,smoke=args.smoke,controllers=controllers,chain_count=len(chains),chains=chains,
             per_prior=summarize(chains,controllers),native_exclusions=[e for row in grid.values() for e in row['excluded']],
             timings=dict(environment_actions=actions,batches=len(time_rows),batch_seconds_sum=sum(r['end_to_end_wall'] for r in time_rows),
                          batch_setup_seconds_sum=sum(r['init_wall'] for r in time_rows),
                          **telemetry),
             independence='worlds and streams are repeated measures; bootstrap resamples four controller means within prior',
             caveats=['U uses no graph; graph repair and graph-to-GO distances are not defined',
                      'SEA-A uses N acquisition orders with no independent rollouts',
                      'GO is used only to score frozen graph signatures; no matched GO behavioral rollout',
                      'Native qualification is conditionally defined and common; no policy-outcome filtering'])
    args.out.write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps({k:out[k] for k in ('verified','smoke','chain_count','native_exclusions','timings')}),flush=True)


if __name__=='__main__':
    main()
