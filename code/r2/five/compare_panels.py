"""CPU-only, identity-paired sensitivity comparison of two complete full panels.

Example, from a results directory:
  python ../code/r2/five/compare_panels.py --primary formal/full \
      --comparison comparison/formal/full --out comparison.json

Standard library only. This diagnostic does not replace or relax the strict
trajectory-identity assertions in reduce_five.py. Output contains no input paths.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations, permutations, product
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean

PPO = (2026081911, 2026081912, 2026081913, 2026081914)
BC = (29001101, 29001102)
ACTORS = PPO + BC
PRIORS = ('P1', 'P2', 'CD', 'DE')
STREAMS = (301, 302)
TARGETS = 'ABCDE'
FOCAL = dict(P1='AB', P2='BC', CD='CD', DE='DE')
TOL = 1e-12


def read(path):
    return json.loads(path.read_bytes())


def weights_lookup(path):
    rows = read(path)['models']
    assert len(rows) == len({r['actor'] for r in rows})
    result = {r['actor']: r for r in rows}
    assert set(result) == set(ACTORS), 'Weight map must identify all six fits.'
    for row in rows:
        for key in ('original_sha256', 'behavior_sha256'):
            value = row[key]
            assert len(value) == 64 and all(c in '0123456789abcdef' for c in value)
        assert isinstance(row['role'], str) and row['role']
    return result


def verify_models(actor, primary, comparison, mapping):
    known = mapping[actor]
    allowed = {known['original_sha256'], known['behavior_sha256']}
    for record in (primary, comparison):
        assert record['actor'] == actor and record['role'] == known['role']
        assert record['sha256'] in allowed, ('Unregistered model container', actor)
    return dict(actor=actor, role=known['role'], primary_sha256=primary['sha256'],
                comparison_sha256=comparison['sha256'],
                identical_container=primary['sha256'] == comparison['sha256'])


def probability(g, i, j):
    k = 5*i+j
    return g['alpha'][k]/(g['alpha'][k]+g['beta'][k])


def distribution(g, free):
    options = [j for j in free if all(probability(g, i, j) <= .5 for i in free if i != j)]
    if not options:
        costs = {j: sum(probability(g, i, j) for i in free if i != j) for j in free}
        options = [j for j in free if isclose(costs[j], min(costs.values()), abs_tol=TOL)]
    return [1/len(options) if j in options else 0. for j in range(5)]


def repair(g, prior):
    tv = {free: 1-distribution(g, free)[free[0]] for n in range(1, 6)
          for free in combinations(range(5), n)}
    a, b = map(TARGETS.index, FOCAL[prior])
    fw, bw = probability(g, a, b), probability(g, b, a)
    return dict(full31=int(not any(tv.values())),
                full5=int(not any(tv[tuple(range(i, 5))] for i in range(5))),
                direction_partial=int(fw == bw == .5),
                direction_full=int(fw > .5 and bw <= .5), wrong_edge_off=int(bw <= .5),
                graph_exact=int(all((i < j) == (probability(g, i, j) > .5)
                                    for i, j in permutations(range(5), 2))),
                TV31=fmean(tv.values()), forward=fw, reverse=bw)


def prepared(row, name):
    arm = row['arms'][name]; n = arm['step_count']; hits = arm['first_hit_steps']
    assert 0 < n <= 10000 and len(arm['actions']) == n
    assert all(isinstance(x, int) and 0 <= x < 17 for x in arm['actions'])
    assert sum(arm['target_action_counts'].values()) == n and arm['optimizer_steps'] == 0
    assert set(hits) == set(TARGETS) and all(t is None or 0 < t <= n for t in hits.values())
    depth = next((i for i, t in enumerate(TARGETS) if hits[t] is None), 5)
    assert arm['R'] == depth/5 and arm['canonical_prefix_depth'] == depth
    assert arm['Q'] == sum(t is not None for t in hits.values())/5
    assert arm['E_hit'] == (hits['E'] is not None) and arm['full_chain'] == (depth == 5)
    assert arm['final_achievements'] == {k: v is not None for k, v in hits.items()}
    assert isfinite(arm['native_return'])
    decisions = arm['decisions']; assert decisions and decisions[0][0] == 0
    timeline = []
    for q, (start, mask, target, pair) in enumerate(decisions):
        end = decisions[q+1][0] if q+1 < len(decisions) else n
        assert 0 <= end-start <= 1000
        assert mask == ''.join('1' if hits[t] is not None and hits[t] <= start else '0' for t in TARGETS)
        timeline.extend((target, i-start) for i in range(start, end))
    assert len(timeline) == n
    assert Counter(t for t, age in timeline) == Counter({k:v for k,v in arm['target_action_counts'].items() if v})
    before, after = row['before'][name], row['after'][name]
    if row['phase'] == 'eval':
        assert before == after and not arm['updates'] and not arm['challenges']
    else:
        for i, j in permutations(range(5), 2):
            k = 5*i+j
            for field, a, b in (('alpha', i, j), ('beta', j, i)):
                x, y = hits[TARGETS[a]], hits[TARGETS[b]]
                assert after[field][k] == before[field][k] + (x is not None and y is not None and x < y)
        assert not any(after['pending_positive']+after['pending_counter'])
    return dict(row=row, arm=arm, name=name, actions=tuple(arm['actions']), timeline=tuple(timeline))


def load_actor(root, actor):
    folder = root/str(actor); complete = read(folder/'complete.json')
    assert complete['actor'] == actor and complete['suite'] == 'full' and not complete['smoke']
    assert complete['acquisition'] == 40 and complete['evaluation'] == 100
    assert set(map(tuple, complete['contexts'])) == set(product(PRIORS, STREAMS))
    bank = read(folder/'bank.json'); rows = {}; freezes = {}; groups = defaultdict(list)
    for prior, stream in product(PRIORS, STREAMS):
        chain = folder/f'{prior}_{stream}'; freeze = read(chain/'freeze.json')
        freezes[prior, stream] = freeze
        previous = None
        for phase, count in (('acq', 40), ('eval', 100)):
            entries = bank[f'{prior}_{stream}'][phase]
            assert len(entries) == len({e['world'] for e in entries}) == count
            for ordinal, entry in enumerate(entries, 1):
                world = entry['world']; row = read(chain/f'{phase}_{world}.json')
                assert row['identity'] == [prior, actor, stream, world]
                assert row['phase'] == phase and row['ordinal'] == ordinal
                assert row['start_digest'] == entry['digest']
                expected = set(freeze['graphs']) - ({'F', 'O'} if phase == 'acq' else set())
                assert set(row['arms']) == expected == set(row['before']) == set(row['after'])
                if phase == 'acq':
                    if previous:
                        assert row['before'] == previous['after'] and row['previous_history'] == previous['history']
                    previous = row
                else:
                    assert row['before'] == row['after'] == freeze['graphs']
                    assert row['previous_history'] == row['history'] == freeze['history']
                values = {a: prepared(row, a) for a in sorted(row['arms'])}
                rows[prior, stream, phase, world] = values
                groups[phase, stream, world].extend(values.values())
            if phase == 'acq':
                assert all(g == freeze['graphs'][a] for a, g in previous['after'].items())
                assert all(h == freeze['history'][a] for a, h in previous['history'].items())
    assert bank['P2_301'] == bank['CD_301'] == bank['DE_301']
    assert bank['P2_302'] == bank['CD_302'] == bank['DE_302']
    return dict(rows=rows, freezes=freezes, bank=bank, groups=groups)


def first_difference(a, b):
    return next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))


def census(panel, actor):
    counts = Counter(); events = []; grouped = Counter(); maps = set()
    for (phase, stream, world), values in panel['groups'].items():
        digests = {v['row']['start_digest'] for v in values}; assert len(digests) == 1
        map_key = (phase, stream, world, next(iter(digests)))
        for left, right in combinations(values, 2):
            counts['arm_pair_comparisons'] += 1
            if left['actions'] == right['actions']:
                counts['same_complete_actions'] += 1
                counts['same_actions_outcome_inconsistency'] += any(left['arm'][k] != right['arm'][k]
                    for k in ('R', 'first_hit_steps', 'stop_reason', 'step_count'))
                continue
            t = first_difference(left['actions'], right['actions'])
            limit = min(len(left['actions']), len(right['actions']))
            if left['timeline'][:min(t+1, limit)] != right['timeline'][:min(t+1, limit)]:
                continue
            if t == limit:
                counts['common_prefix_different_length'] += 1
                continue
            counts['common_history_action_divergent_pairs'] += 1
            grouped[map_key] += 1; maps.add(map_key)
            priors = [x['row']['identity'][0] for x in (left, right)]
            events.append(dict(actor=actor, phase=phase, stream=stream, world=world, priors=priors,
                arms=[left['name'], right['name']], first_action_index=t,
                actions=[x['actions'][t] for x in (left, right)], target_age=left['timeline'][t],
                same_recorded_hit_history=(
                    {k:v for k,v in left['arm']['first_hit_steps'].items() if v is not None and v <= t}
                    == {k:v for k,v in right['arm']['first_hit_steps'].items() if v is not None and v <= t}),
                R=[x['arm']['R'] for x in (left, right)],
                native_return=[x['arm']['native_return'] for x in (left, right)]))
    counts['fit_map_groups_with_divergence'] = len(maps)
    return dict(actor=actor, counts=dict(counts), events=events,
                map_groups=[dict(phase=k[0], stream=k[1], world=k[2], start_digest=k[3], pairs=n)
                            for k, n in sorted(grouped.items())])


def outcomes(arm):
    return dict(R=arm['R'], Q=arm['Q'], E_hit=int(arm['E_hit']), full_chain=int(arm['full_chain']),
                actions=arm['step_count'], native_return=arm['native_return'], queries=len(arm['decisions']),
                **{'hit_'+t: int(arm['first_hit_steps'][t] is not None) for t in TARGETS})


class Paired:
    def __init__(self):
        self.n = 0; self.flags = Counter(); self.values = defaultdict(lambda: [[], []])

    def add(self, primary, comparison, flags=None):
        assert primary.keys() == comparison.keys()
        self.n += 1; self.flags.update({k:int(v) for k,v in (flags or {}).items()})
        for k in primary:
            self.values[k][0].append(primary[k]); self.values[k][1].append(comparison[k])

    def result(self):
        metrics = {}
        for k, (a, b) in self.values.items():
            d = [y-x for x,y in zip(a,b)]
            metrics[k] = dict(primary=fmean(a), comparison=fmean(b), delta=fmean(d),
                changed=sum(x != 0 for x in d), changed_gt_1e_12=sum(abs(x) > TOL for x in d),
                max_abs_delta=max(map(abs,d)))
        return dict(n=self.n, flags=dict(self.flags), metrics=metrics)


def compare_actor(primary, comparison, actor):
    assert primary['bank'] == comparison['bank']
    assert primary['rows'].keys() == comparison['rows'].keys()
    cells = defaultdict(Paired); count = Counter(); examples = []
    for (prior, stream, phase, world), arms in primary['rows'].items():
        other = comparison['rows'][prior, stream, phase, world]
        assert arms.keys() == other.keys(); count['world_records'] += 1
        for name, a in arms.items():
            b = other[name]; x, y = a['arm'], b['arm']; count['arm_episodes'] += 1
            flags = {k+'_changed': x[k] != y[k] for k in ('R','first_hit_steps','actions','decisions',
                'native_return','step_count','stop_reason','target_action_counts')}
            flags['native_return_changed_gt_1e_12'] = abs(x['native_return']-y['native_return']) > TOL
            flags['target_schedule_changed'] = [d[:3] for d in x['decisions']] != [d[:3] for d in y['decisions']]
            for field in ('before','after','previous_history','history'):
                flags[field+'_changed'] = a['row'][field][name] != b['row'][field][name]
            for t in TARGETS:
                h, j = x['first_hit_steps'][t], y['first_hit_steps'][t]
                flags['hit_time_'+t+'_changed'] = h != j
                flags['hit_'+t+'_gained'] = h is None and j is not None
                flags['hit_'+t+'_lost'] = h is not None and j is None
            count.update({k:int(v) for k,v in flags.items()})
            cells[prior, stream, phase, name].add(outcomes(x), outcomes(y), flags)
            if flags['actions_changed']:
                t = first_difference(a['actions'],b['actions']); limit=min(len(a['actions']),len(b['actions']))
                examples.append(dict(actor=actor, prior=prior, stream=stream, phase=phase, world=world,
                    arm=name, first_action_index=t, length_only=t == limit,
                    first_actions=[v['actions'][t] if t < len(v['actions']) else None for v in (a,b)],
                    target_ages=[v['timeline'][t] if t < len(v['timeline']) else None for v in (a,b)],
                    common_recorded_target_age_history=a['timeline'][:min(t+1,limit)] == b['timeline'][:min(t+1,limit)],
                    R=[x['R'],y['R']], native_return=[x['native_return'],y['native_return']]))
    repairs = []
    assert primary['freezes'].keys() == comparison['freezes'].keys()
    for (prior,stream), freeze in primary['freezes'].items():
        other=comparison['freezes'][prior,stream]; assert freeze['graphs'].keys() == other['graphs'].keys()
        for arm,g in freeze['graphs'].items():
            x,y=repair(g,prior),repair(other['graphs'][arm],prior)
            cells[prior,stream,'frozen',arm].add(x,y)
            repairs.append(dict(actor=actor,prior=prior,stream=stream,arm=arm,primary=x,comparison=y,
                changed=[k for k in x if x[k] != y[k]],
                graph_counts_changed=any(g[k] != other['graphs'][arm][k] for k in ('alpha','beta'))))
    return dict(actor=actor,counts=dict(count),cells={'/'.join(map(str,k)):v.result() for k,v in cells.items()},
                frozen_repair=repairs,action_divergences=examples)


def aggregate(records):
    result={}
    for group,actors in (('PPO4',PPO),('BC2',BC)):
        cells=defaultdict(list)
        for actor in actors:
            for key,cell in records[str(actor)]['cells'].items():
                prior,stream,phase,arm=key.split('/')
                for metric,v in cell['metrics'].items():
                    cells[prior,phase,arm,metric,actor].append((v['primary'],v['comparison']))
        out=defaultdict(dict)
        for (prior,phase,arm,metric,actor),values in cells.items():
            assert len(values)==2
            a,b=(fmean(v[i] for v in values) for i in (0,1))
            out[f'{prior}/{phase}/{arm}/{metric}'][str(actor)]=dict(primary=a,comparison=b,delta=b-a)
        result[group]={k:dict(fits=v,primary=fmean(x['primary'] for x in v.values()),
            comparison=fmean(x['comparison'] for x in v.values()),delta=fmean(x['delta'] for x in v.values()))
            for k,v in out.items()}
    return result


def census_summary(records):
    result={}
    for group,actors in (('PPO4',PPO),('BC2',BC)):
        counts=Counter(); maps=set()
        for actor in actors:
            row=records[str(actor)]; counts.update(row['counts'])
            maps.update((v['phase'],v['stream'],v['world'],v['start_digest']) for v in row['map_groups'])
        result[group]=dict(counts=counts,distinct_map_keys_with_divergence=len(maps))
    return result


def safe_protocol(record):
    # Deliberately omit paths, arbitrary notes and model filenames.
    out = {k:record[k] for k in ('device','torch','width','window','horizon','eval_width','workers') if k in record}
    scripts = record.get('scripts', {})
    out['scripts'] = {k:scripts[k] for k in ('five.py','fixed.py','selectors_r2.py') if k in scripts}
    return out


def compare(primary, comparison, mapping):
    records={}; within=[{},{}]; models={}; protocols={}; reference_bank=None
    for actor in ACTORS:
        folders=[root/str(actor) for root in (primary,comparison)]
        models[str(actor)]=verify_models(actor,*(read(f/'model.json') for f in folders),mapping)
        protocols[str(actor)]=dict(zip(('primary','comparison'),(safe_protocol(read(f/'protocol.json')) for f in folders)))
        left=load_actor(primary,actor)
        right=left if primary.resolve()==comparison.resolve() else load_actor(comparison,actor)
        if reference_bank is not None: assert left['bank']==reference_bank
        reference_bank=left['bank']
        records[str(actor)]=compare_actor(left,right,actor)
        within[0][str(actor)]=census(left,actor)
        within[1][str(actor)]=within[0][str(actor)] if right is left else census(right,actor)
        print('completed fit',actor,flush=True)
    assert sum(r['counts']['world_records'] for r in records.values()) == 6720
    assert sum(r['counts']['arm_episodes'] for r in records.values()) == 61120
    repair_counts={}
    for group,actors in (('PPO4',PPO),('BC2',BC)):
        c=Counter()
        for actor in actors:
            for row in records[str(actor)]['frozen_repair']:
                c['fit_stream_condition_arm_graphs']+=1
                for key in row['primary']:
                    c[key+'_changed']+=row['primary'][key] != row['comparison'][key]
        repair_counts[group]=c
    return dict(schema='paired-full-panels-v1',delta='comparison minus primary',models=models,protocols=protocols,
        definitions=dict(direction_partial='Focal forward and reverse probabilities both equal 0.5; not full31 repair.',
            common_history='Identical action prefix and target/age at every step through the first unequal action.',
            map_group='Within a fit, phase/stream/world/start digest, combining reused P2/CD/DE conditions.',
            statistical_unit='Two streams averaged within each fit, then PPO4 and BC2 separately. No pooling of strategies, reused maps or platforms as independent fits.',
            scope='Sensitivity of recorded pipelines; model-container mapping does not isolate a causal hardware effect.',
            limitation='Common recorded history does not include full observations, hidden states or logits.'),
        aligned=records,fit_condition_summary=aggregate(records),frozen_repair_change_counts=repair_counts,
        within_primary=dict(fits=within[0],summary=census_summary(within[0])),
        within_comparison=dict(fits=within[1],summary=census_summary(within[1])))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary',type=Path,required=True)
    parser.add_argument('--comparison',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--weights-map',type=Path,default=Path(__file__).with_name('weights_map.json'))
    args=parser.parse_args()
    assert not args.out.exists(), 'Output already exists; choose a new filename.'
    data=compare(args.primary,args.comparison,weights_lookup(args.weights_map))
    with args.out.open('x',encoding='utf-8') as stream:
        json.dump(data,stream,indent=2,allow_nan=False)
    print('comparison complete')


if __name__=='__main__':
    main()
