"""Independent reduction of actuation, pair evidence and frozen-graph results."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations, permutations, product
import json
from math import isclose, log
from pathlib import Path
from statistics import fmean, stdev
import tarfile

TARGETS = 'ABCDE'
FOCAL = dict(P1='AB', P2='BC', CD='CD', DE='DE')
H4 = tuple(range(2026081911, 2026081915))
BC = (29001101, 29001102)
OLD = {'study2': {'N':'U', 'S':'D'}, 'study4': {'LegacyES':'ES'},
       'study3': {'X':'E'}, 'study5': {'F':'L5_0', 'N':'L5_N', 'LegacyES':'L5_ES'}}
BASES = {'study2': {'P1':1300001,'P2':1320001}, 'study4': {'P1':1400001,'P2':1360001},
         'study3': {'P2':1340001}, 'study5': {'L5':1380001}}


def read(path):
    return json.loads(path.read_bytes())


def old_rows(release, suite):
    out = {}
    if suite not in OLD:
        return out
    with tarfile.open(release / 'data/raw' / (suite+'.tar.gz'), 'r:gz') as archive:
        for e in archive:
            if not e.isfile() or '/world_' not in e.name:
                continue
            row = json.load(archive.extractfile(e))
            prior = e.name.split('/')[0] if len(BASES[suite]) > 1 else next(iter(BASES[suite]))
            a, s, w = row['identity'][-3:]
            assert (prior,a,s,w) not in out
            out[prior,a,s,w] = row
    assert len(out) == len(BASES[suite]) * 8 * 140
    return out


def check_arm(arm):
    steps = arm['step_count']
    hits = arm['first_hit_steps']
    assert all(s is None or 0 < s <= steps for s in hits.values())
    assert 0 < steps <= 10000
    assert arm['final_achievements'] == {k:t is not None for k,t in hits.items()}
    n = next((j for j,t in enumerate(TARGETS) if hits[t] is None), 5)
    assert n == arm['canonical_prefix_depth'] and arm['R'] == n/5
    if 'target_action_counts' in arm:
        assert steps == sum(arm['target_action_counts'].values()) and arm['optimizer_steps'] == 0
    if 'actions' in arm:
        assert steps == len(arm['actions']) and all(0 <= a < 17 for a in arm['actions'])
    return hits


def probability(g, i, j):
    k = i*5+j
    return g['alpha'][k]/(g['alpha'][k]+g['beta'][k])


def dist(g, free):
    options = [j for j in free if all(probability(g,i,j) <= .5 for i in free if i != j)]
    if not options:
        costs = {j:sum(probability(g,i,j) for i in free if i != j) for j in free}
        options = [j for j in free if isclose(costs[j],min(costs.values()),abs_tol=1e-12)]
    return tuple(1./len(options) if i in options else 0. for i in range(5))


def graph_stats(g, prior):
    # The canonical transitive closure always selects the first unfinished goal.
    tv = {mask:1.-dist(g,mask)[mask[0]] for n in range(1,6)
          for mask in combinations(range(5),n)}
    reachable = [tv[tuple(range(i,5))] for i in range(5)]
    out = dict(TV31=fmean(tv.values()), TV5=fmean(reachable),
               full31=int(not any(tv.values())), full5=int(not any(reachable)),
               graph_exact=int(all((i<j)==(probability(g,i,j)>.5) for i,j in permutations(range(5),2))))
    if prior in FOCAL:
        i,j = map(TARGETS.index,FOCAL[prior])
        fw,bw = probability(g,i,j),probability(g,j,i)
        out.update(forward=fw,reverse=bw,direction_full=int(fw>.5 and bw<=.5),
                   direction_partial=int(fw==bw==.5), wrong_edge_off=int(bw<=.5))
    return out


def ordered(hits,a,b):
    return hits[a] is not None and hits[b] is not None and hits[a] < hits[b]


def verify_update(before, after, hits):
    for i,j in permutations(range(5),2):
        k = i*5+j
        for key,x,y in (('alpha', i,j), ('beta', j,i)):
            assert after[key][k] == before[key][k]+ordered(hits,TARGETS[x],TARGETS[y])
    assert not any(after['pending_positive']+after['pending_counter'])


def crosscheck_selection(row, name, arm):
    """Independently replay query opening, eligibility, direct TV and tie choice."""
    masks,used=set(),set()
    before=row['before'][name]
    state=row['previous_history'][name]
    hits=arm['first_hit_steps']
    checks=Counter()
    for q, ((step,mask,target,key),audit) in enumerate(zip(arm['decisions'],arm['query_audit'],strict=True)):
        g=before
        for update in arm['updates']:
            if update['step']>step or update['reason']!='window':
                continue
            g={k:before[k][:] for k in ('alpha','beta')}
            for i,j in permutations(range(5),2):
                a,b=TARGETS[i],TARGETS[j]
                if ordered(hits,a,b) and hits[b]<=update['step']:
                    g['alpha'][5*i+j]+=1.
                    g['beta'][5*j+i]+=1.
        missing=[i for i,b in enumerate(mask) if b=='0']
        if not missing:
            assert target is None
            continue
        support=dist(g,missing)
        assert list(support)==audit['support']
        if name in ('N','S','X'):
            if name=='X':
                forced=next((t for t in 'ABC' if mask[TARGETS.index(t)]=='0'),None)
                assert (audit['reason']=='forced')==bool(forced)
                if forced:
                    assert target==forced
            continue
        delay={'G':1,'LegacyG':1,'Delay2':2,'Delay3':3}.get(name,0)
        if q<delay or mask in masks or len(used)>=3:
            assert key is None
            continue
        candidates=[]
        for j in missing:
            blockers=[i for i in missing if i!=j and probability(g,i,j)>.5]
            if len(blockers)!=1 and not name.startswith('Wide'):
                continue
            for i in blockers:
                code='|'.join(sorted([TARGETS[j],TARGETS[i]]))
                old=state.get(code,{})
                if not support[i] or code in used or old.get('retired') or old.get('cooldown_until_world',0)>=row['ordinal']:
                    continue
                alt={k:g[k][:] for k in ('alpha','beta')}
                alt['alpha'][5*i+j],alt['beta'][5*i+j]=1.,9.
                impact=.5*sum(abs(x-y) for x,y in zip(support,dist(alt,missing)))
                p=probability(g,j,i)
                entropy=-p*log(p)-(1-p)*log(1-p)
                score=1. if name.endswith('Random') else entropy if name.endswith('UQ') else impact
                candidates.append((code,TARGETS[j],TARGETS[i],len(blockers),impact,p,score))
        candidates.sort(key=lambda c:c[0])
        recorded=audit.get('candidates',[])
        assert len(recorded)==len(candidates)
        for x,y in zip(recorded,candidates):
            assert x[:3]==list(y[1:4]) and isclose(x[3],y[4],abs_tol=1e-12) and x[4]==y[5]
        checks['tv_scores_checked']+=len(candidates)
        if not candidates or (name=='WideSkip' and max(c[-1] for c in candidates)==0.):
            assert key is None
            continue
        best=max(c[-1] for c in candidates)
        tied=[c for c in candidates if isclose(best,c[-1],abs_tol=1e-12)]
        assert audit['tied']==len(tied)
        u=audit['ordinary_u' if name.startswith('Legacy') else 'challenge_u']
        selected=tied[int(u*len(tied))]
        assert key==selected[0] and target==selected[1]
        checks['tie_breaks_checked']+=len(tied)>1
        masks.add(mask)
        used.add(key)
    return checks


def acquisition(arm, prior, name, totals):
    hits = arm['first_hit_steps']
    a,b = FOCAL.get(prior,'--')
    prefix = TARGETS.index(a) if prior in FOCAL else -1
    c = totals
    c['worlds'] += 1
    c['actions'] += arm['step_count']
    c['prefix_reached'] += (arm['canonical_prefix_depth']>=prefix) if prefix>=0 else 0
    c['ordered'] += ordered(hits,a,b) if prefix>=0 else 0
    if prior=='L5':
        c['A_before_C'] += ordered(hits,'A','C')
    c['reverse_order'] += ordered(hits,b,a) if prefix>=0 else 0
    c['queries'] += len(arm['decisions'])
    c['challenges'] += len(arm['challenges'])
    c['challenge_worlds'] += bool(arm['challenges'])
    c['challenge_actions'] += 0
    c['focal_challenges'] += 0
    c['focal_challenge_ordered'] += 0
    c['zero_impact'] += 0
    c['zero_skipped'] += 0
    c['ties'] += 0
    c['multiple_candidates'] += 0
    c['fallback_queries'] += 0
    c['focal_requests'] += 0
    c['focal_hit_in_window'] += 0
    c['pre_prefix_challenges'] += 0
    c['prefix_mask_queries'] += 0
    c['table_in_pair'] += 0
    c['focal_first_step_sum'] += 0
    c['focal_first_query_sum'] += 0
    c['focal_request_worlds'] += 0
    c['ordered_challenges'] += 0
    c['first_challenge_step_sum'] += 0
    c['first_challenge_ordinal_sum'] += 0
    challenge = {k['selection_index']:k for k in arm['challenges']}
    assert len(challenge)==len(arm['challenges'])<=3
    assert len({k['mask'] for k in challenge.values()})==len({k['pair_key'] for k in challenge.values()})==len(challenge)
    asked = False
    for q, ((start,mask,target,key),audit) in enumerate(zip(arm['decisions'],arm['query_audit'],strict=True)):
        end = arm['decisions'][q+1][0] if q+1 < len(arm['decisions']) else arm['step_count']
        assert mask == ''.join('1' if hits[t] is not None and hits[t]<=start else '0' for t in TARGETS)
        assert 0 <= end-start <= 1000
        assert (q in challenge) == (key is not None)
        c['prefix_mask_queries'] += bool(prefix>=0 and mask=='1'*prefix+'0'*(5-prefix))
        c['zero_skipped'] += audit['reason']=='all_zero'
        c['fallback_queries'] += audit.get('n_unblocked')==0 and mask!='11111'
        if target==a and end>start:
            c['focal_requests'] += 1
            c['focal_hit_in_window'] += hits[a] is not None and start<hits[a]<=end
            if not asked:
                c['focal_request_worlds'] += 1
                c['focal_first_step_sum'] += start
                c['focal_first_query_sum'] += q+1
                asked=True
        if key is None:
            continue
        k = challenge[q]
        assert k['probe_target']==target and k['mask']==mask and k['step']==start
        assert k['ordered_pair_yield']==ordered(hits,*k['pair'])
        assert q >= {'G':1,'LegacyG':1,'Delay2':2,'Delay3':3}.get(name,0)
        if q==min(challenge):
            c['first_challenge_step_sum'] += start
            c['first_challenge_ordinal_sum'] += q+1
        c['ordered_challenges'] += k['ordered_pair_yield']
        c['challenge_actions'] += end-start
        c['pre_prefix_challenges'] += mask.count('1')<prefix
        c['table_in_pair'] += 'A' in k['pair']
        c['focal_challenges'] += k['pair']==[a,b]
        c['focal_challenge_ordered'] += k['pair']==[a,b] and k['ordered_pair_yield']
        c['zero_impact'] += k['decision_impact']==0
        c['ties'] += audit['tied']>1
        c['multiple_candidates'] += len(audit['candidates'])>1
        if name=='WideSkip':
            assert k['decision_impact']>0


def compare_archived(c, old, new, phase):
    old = historical_corrected_steps(old,phase)
    c['archive_extra_step'] += int(old.get('extra_step',False))
    check_arm(old)
    c['rows'] += 1
    fields = ('R','first_hit_steps','native_return','step_count','stop_reason','target_action_counts')
    c['any_difference'] += any(old[k]!=new[k] for k in fields)
    for k in fields:
        c[k+'_changed'] += old[k]!=new[k]
    c['old_sum_R'] += old['R']
    c['new_sum_R'] += new['R']


def historical_corrected_steps(old,phase):
    # Old evaluators checked target=None at loop entry after the last hit.
    # Their loop index therefore counts one extra unexecuted action here.
    executed = sum(old['target_action_counts'].values())
    if old['step_count']==executed:
        return old
    assert (old['stop_reason']=='ALL_TARGETS_COMPLETE' and phase=='eval'
            and old['step_count']==executed+1 and old['first_hit_steps']['E']==executed)
    return dict(old,step_count=executed,extra_step=True)


def compare_matched(row, counts):
    for a,b in [('ES','SingleRandom'),('ES','SingleUQ'),('ES','WideSkip'),('ES','LegacyES'),
                ('G','LegacyG'),('ES','WideDI'),('WideDI','WideSkip'),('WideDI','WideUQ'),
                ('WideRandom','WideUQ'),('N','G'),('N','ES')]:
        if a not in row['arms'] or b not in row['arms']:
            continue
        first,second=row['arms'][a],row['arms'][b]
        rec=counts[row['identity'][0]+'/'+row['phase']+'/'+a+'_'+b]
        rec['episodes']+=1
        rec['same_graph_in']+=row['before'][a]==row['before'][b]
        rec['same_graph_out']+=row['after'][a]==row['after'][b]
        rec['same_schedule_and_pairs']+=first['decisions']==second['decisions']
        targets_equal=[q[:3] for q in first['decisions']]==[q[:3] for q in second['decisions']]
        rec['same_schedule']+=targets_equal
        rec['same_primitive_actions']+=first['actions']==second['actions']
        rec['same_R']+=first['R']==second['R']
        if targets_equal:
            assert first['actions']==second['actions'],(row['identity'],a,b)


def chain(suite, path, prior, actor, stream, bank, archive, differences, matched=None):
    mutable, frozen = None, read(path/'freeze.json')
    hist = None
    totals = defaultdict(Counter)
    scores = defaultdict(list)
    rewards = defaultdict(list)
    for phase,expected in [('acq',40),('eval',100)]:
        ids = [entry['world'] for entry in bank[phase]]
        assert len(ids)==len(set(ids))==expected
        if suite in BASES:
            first = BASES[suite][prior] + 10000*(phase=='eval')
            expected_ids = list(range(first,first+expected))
            if suite=='study5' and phase=='eval':
                expected_ids.remove(1390061)
                expected_ids.append(1390101)
            assert ids==expected_ids
        if phase=='eval':
            assert all(v==frozen['graphs'][a] for a,v in mutable.items())
            assert all(v==frozen['history'][a] for a,v in hist.items())
            signatures={a:[r for i,r in enumerate(rows) if i in (0,16,24,28,30)]
                        for a,rows in frozen['signatures'].items()}
            equivalent=[(a,b) for a,b in combinations(signatures,2) if signatures[a]==signatures[b]]
        for i,entry in enumerate(bank[phase],1):
            world = entry['world']
            row = read(path/(phase+'_'+str(world)+'.json'))
            assert row['identity']==[prior,actor,stream,world]
            assert row['start_digest']==entry['digest'] and row['ordinal']==i and row['phase']==phase
            if phase=='acq' and mutable is not None:
                assert row['before']==mutable and row['previous_history']==hist
            if phase=='eval':
                assert row['before']==row['after']==frozen['graphs']
                assert row['previous_history']==row['history']==frozen['history']
                for a,b in equivalent:
                    assert row['arms'][a]['actions']==row['arms'][b]['actions'], (path,world,a,b)
                    assert row['arms'][a]['first_hit_steps']==row['arms'][b]['first_hit_steps']
            assert row['before'].keys()==row['after'].keys()==row['arms'].keys()
            if suite=='full' and matched is not None:
                compare_matched(row,matched)
            step_draws, challenge_draws = {}, {}
            for a,arm in row['arms'].items():
                hits = check_arm(arm)
                for decision,audit in zip(arm['decisions'],arm['query_audit'],strict=True):
                    assert step_draws.setdefault(decision[0],audit['ordinary_u'])==audit['ordinary_u']
                for q,audit in enumerate(arm['query_audit']):
                    assert challenge_draws.setdefault(q,audit['challenge_u'])==audit['challenge_u']
                if phase=='acq':
                    verify_update(row['before'][a],row['after'][a],hits)
                    acquisition(arm,prior,a,totals[a])
                    checks=crosscheck_selection(row,a,arm)
                    for metric in ('tv_scores_checked','tie_breaks_checked'):
                        totals[a][metric] += checks[metric]
                else:
                    assert not arm['challenges'] and not arm['updates']
                    scores[a].append(arm['R'])
                    rewards[a].append(arm['native_return'])
                if archive:
                    record=archive[prior,actor,stream,world]
                    source=OLD[suite].get(a,a)
                    old = record['arms'][source]
                    compare_archived(differences[phase,prior,a],old,arm,phase)
                    if phase=='acq' and i==40:
                        prev=graph_stats(record['graphs_after'][source],prior)
                        current=graph_stats(row['after'][a],prior)
                        delta=differences[phase,prior,a]
                        for k in ('full31','full5','TV31','TV5','direction_full','direction_partial'):
                            if k in current:
                                delta[k+'_changed']+=prev[k]!=current[k]
            if phase=='acq':
                mutable,hist = row['after'],row['history']
    metrics = {a:dict(R=fmean(scores[a]),native_return=fmean(rewards[a]),**graph_stats(g,prior),**totals[a])
               for a,g in frozen['graphs'].items()}
    for a in metrics:
        metrics[a]['matching_action_pairs']=sum(a in pair for pair in equivalent)*100
        if prior=='L5':
            metrics[a]['AC_active']=int(probability(frozen['graphs'][a],0,2)>.5)
    return metrics,scores


def exact_interval(values):
    assert len(values)==4
    ordered_values = sorted(fmean(sample) for sample in product(values,repeat=4))
    def quantile(p):
        x = (len(ordered_values)-1)*p
        i = int(x)
        return ordered_values[i]+(x-i)*(ordered_values[i+1]-ordered_values[i])
    return [quantile(.025),quantile(.975)]


def world_interval(values):
    assert len(values)==100
    d = stdev(values)*1.9842169515086827/10
    return [fmean(values)-d,fmean(values)+d]


def report(group, actors, streams, metrics, scores, suite):
    conditions = list(metrics[actors[0],streams[0]])
    effects, arms = {},{}
    for a in conditions:
        cells = [metrics[c,s][a] for c in actors for s in streams]
        keys = cells[0].keys()
        assert all(row.keys()==keys for row in cells)
        arms[a] = dict(means={k:fmean(v[k] for v in cells) for k in keys},
                  totals={k:sum(v[k] for v in cells) for k in keys if k not in ('R','native_return','TV31','TV5','forward','reverse')})
    contrasts = [(a,b) for a in conditions for b in ('N','F') if a!=b]
    contrasts += [('N','S'),('G','ES'),('LegacyES','ES'),('LegacyG','G'),('ES','SingleRandom'),
                  ('ES','SingleUQ'),('WideSkip','WideDI'),('WideDI','WideRandom'),('WideDI','WideUQ'),
                  ('ES','WideDI'),('SingleRandom','WideRandom'),('SingleUQ','WideUQ'),
                  ('Delay2','G'),('Delay3','G'),('X','O')]
    for a,b in contrasts:
        if a not in conditions or b not in conditions:
            continue
        paired = {(c,s):[x-y for x,y in zip(scores[c,s][a],scores[c,s][b],strict=True)]
                  for c in actors for s in streams}
        fit = [fmean(fmean(paired[c,s]) for s in streams) for c in actors]
        chains = [fmean(v) for v in paired.values()]
        entry = dict(delta=fmean(fit),fit=fit,chains=chains,
                     positive=sum(x>0 for x in chains),negative=sum(x<0 for x in chains),
                     zero=sum(x==0 for x in chains))
        if group=='H4':
            entry['fit_interval']=exact_interval(fit)
            if suite in BASES:
                worlds=[fmean(x) for x in zip(*paired.values(),strict=True)]
                entry['world_interval']=world_interval(worlds)
        secondary={}
        for field in ('full31','full5','direction_full','direction_partial','TV31','TV5','ordered','native_return'):
            if all(field in metrics[c,s][arm] for c,s,arm in product(actors,streams,(a,b))):
                individual=[fmean(metrics[c,s][a][field]-metrics[c,s][b][field] for s in streams) for c in actors]
                secondary[field]=dict(delta=fmean(individual),fit=individual)
                if group=='H4':
                    secondary[field]['fit_interval']=exact_interval(individual)
        entry['paired_secondary']=secondary
        effects[a+'-'+b]=entry
    return dict(actors=actors,streams=streams,arms=arms,contrasts=effects)


def save(out, suite, name, data):
    path = out/(suite+'_'+name+'.json')
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(path)


def study1(release, root=None):
    rows={}
    with tarfile.open(release/'data/raw/study1.tar.gz','r:gz') as archive:
        bank=json.load(archive.extractfile('fixed_contrast_worlds/fixed_contrast_worlds_100.json'))
        worlds=bank['worlds']
        assert len(worlds)==len(set(worlds))==bank['qualified']==100
        assert len(bank['mechanically_ineligible'])+100==bank['examined']
        for actor in H4:
            part=json.load(archive.extractfile(f'fixed_contrast_shards/controller_{actor}.json'))
            assert part['worlds']==worlds
            for row in part['paired_rows']:
                w,s=row['world_seed'],row['stream']
                assert (actor,s,w) not in rows
                assert row['common_action_uniform']['identity']==[actor,w,s] and row['controller_seed']==actor
                rows[actor,s,w]=row
    assert len(rows)==800
    arms=('Correct','P1','P2','P3','P4')
    scores=defaultdict(dict)
    differences=defaultdict(Counter)
    if root is not None:
        for actor in H4:
            folder=root/str(actor)
            meta=read(folder/'complete.json')
            assert meta['actor']==actor and meta['suite']=='study1' and not meta['smoke']
            assert read(folder/'protocol.json')['width']==32
            assert [r['world'] for r in read(folder/'bank.json')]==worlds
        exclusions=read(root/str(H4[0])/'exclusions.json')
        assert {r['world']:r['rejection'] for r in exclusions}=={
            r['world_seed']:r['reason'] for r in bank['mechanically_ineligible']}
    for actor,s,w in product(H4,(0,1),worlds):
        old=rows[actor,s,w]
        if root is None:
            selected=old
        else:
            selected=read(root/str(actor)/f'stream_{s}'/f'eval_{w}.json')
            assert selected['identity']==[actor,s,w]
        for arm in arms:
            original=old['arms'][arm]
            result=selected['arms'][arm]
            check_arm(original)
            check_arm(result)
            scores[actor,s,w][arm]=result['R']
            if root is not None:
                diff=differences[arm]
                diff['rows']+=1
                fields=('step_count','stop_reason','first_hit_steps','R')
                diff['any_difference']+=any(original[k]!=result[k] for k in fields)
                for k in fields:
                    diff[k+'_changed']+=original[k]!=result[k]
        r=scores[actor,s,w]
        r['mean_swap']=fmean(r[a] for a in arms[1:])
        if root is None:
            assert abs(old['paired_R_difference']-(r['Correct']-r['mean_swap']))<1e-12
    arms=(*arms,'mean_swap')
    contrasts={}
    for arm in arms[1:]:
        values={k:r['Correct']-r[arm] for k,r in scores.items()}
        paired=[fmean(values[c,s,w] for c,s in product(H4,(0,1))) for w in worlds]
        fits=[fmean(values[c,s,w] for s,w in product((0,1),worlds)) for c in H4]
        contrasts['Correct-'+arm]=dict(delta=fmean(paired),world_interval=world_interval(paired),
                    positive_worlds=sum(x>0 for x in paired),negative_worlds=sum(x<0 for x in paired),
                    fit=fits,fit_interval=exact_interval(fits))
    return dict(arms={a:fmean(r[a] for r in scores.values()) for a in arms},
                contrasts=contrasts,historical_check=differences,evaluations=len(rows)*5)


def summarize(args):
    suite = args.suite
    root = args.root/suite
    args.out.mkdir(exist_ok=True,parents=True)
    if suite=='study1':
        data=study1(args.release,root)
        save(args.out,suite,'H4',data)
        print(data['arms'])
        return
    archive = old_rows(args.release,suite)
    streams = (0,1) if suite in BASES else (301,302)
    priors = list(BASES.get(suite,FOCAL))
    sets = {'H4':H4}
    if suite=='full':
        sets['BC2']=BC
    for group,actors in sets.items():
        differences = defaultdict(Counter)
        matched = defaultdict(Counter)
        completed = [a for a in actors if (root/str(a)/'complete.json').is_file()]
        print(suite,group,'complete',completed)
        if not completed:
            continue
        byprior = {p:({}, {}) for p in priors}
        rows = []
        reference_bank = None
        for actor in completed:
            folder=root/str(actor)
            meta=read(folder/'complete.json')
            assert meta['actor']==actor and meta['suite']==suite and not meta['smoke']
            assert read(folder/'protocol.json')['width']==32
            bank = read(folder/'bank.json')
            if reference_bank is not None:
                assert bank==reference_bank
            reference_bank=bank
            for prior in priors:
                metrics,scores = byprior[prior]
                for stream in streams:
                    name=f'{prior}_{stream}'
                    if prior in ('CD','DE'):
                        assert bank[name]==bank[f'P2_{stream}']
                    stats,samples=chain(suite,folder/name,prior,actor,stream,bank[name],archive,differences,matched)
                    metrics[actor,stream],scores[actor,stream]=stats,samples
                    rows.extend(dict(prior=prior,actor=actor,stream=stream,arm=a,**fields) for a,fields in stats.items())
        path=args.out/(suite+'_'+group+'_runs.csv')
        with path.open('w',newline='') as f:
            writer=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)
        if len(completed)!=len(actors):
            continue
        data = {p:report(group,actors,streams,*byprior[p],suite) for p in priors}
        data['historical_check']={'/'.join(k):v for k,v in differences.items()}
        if matched:
            data['schedule_agreement']=matched
        save(args.out,suite,group,data)
        for p in priors:
            print(p,{a: round(row['means']['R'],5) for a,row in data[p]['arms'].items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',choices=('study1',*BASES,'full'),required=True)
    parser.add_argument('--root',type=Path,default=Path('results/formal'))
    parser.add_argument('--release',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=Path('analysis'))
    summarize(parser.parse_args())
