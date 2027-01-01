"""Reduce complete timing panels on CPU and compare the controls to archived trajectories."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from itertools import accumulate, combinations
import json
from pathlib import Path
from statistics import fmean
import sys
from zipfile import ZipFile

from run_timing import (PPO, BC, RULES, SCHEMA, STREAMS, Reference, active,
                        check_replay, variants)


def read(path):
    return json.loads(path.read_bytes())


def protocol(root, source, mode):
    p = read(root/'protocol.json')
    assert p['schema'] == SCHEMA and p['mode'] == mode and p['width'] == 32
    assert not p['smoke'] and p['actor'] == source.actor
    assert all(p['model'][k] == source.metadata[k] for k in ('actor', 'role', 'sha256'))
    done = read(root/'complete.json')
    assert done['actor'] == source.actor and not done['smoke'] and done['mode'] == mode
    if mode == 'panel':
        assert done['worlds'] == {'acq':40, 'eval':100}
        assert done['acquisition_lanes'] == 1280 and done['evaluation_lanes'] == 3200
    return done


def load(root, old, mode):
    from compare_panels import prepared
    p, _, s, w = old['identity']
    phase = old['phase']
    row = read(root/f'{p}_{s}'/f'{phase}_{w}.json')
    assert row['schema'] == SCHEMA and row['mode'] == mode
    expected = {'ES','G'} if mode == 'fork' else set(variants(p))
    for field in ('arms','before','after','previous_history','history'):
        assert set(row[field]) == expected
    check_replay(row, old, ('ES',) if mode == 'fork' else RULES[p])
    by_step, by_query = {}, {}
    for name, arm in row['arms'].items():
        prepared(row, name)  # action timeline, hits and both directions of every graph update
        if phase == 'eval':
            assert row['history'][name] == row['previous_history'][name]
        seen = 0
        delay = {'ES':0, 'G':1, 'Delay2':2, 'Delay3':3}[name.removesuffix('_one')]
        limit = 1 if name.endswith('_one') else 3
        for j, (query, audit) in enumerate(zip(arm['decisions'],arm['query_audit'],strict=True)):
            step, mask, target, key = query
            u, v = audit['ordinary_u'], audit['challenge_u']
            assert by_step.setdefault(step, u) == u and by_query.setdefault(j, v) == v
            if phase == 'eval' or seen == limit or j < delay:
                assert key is None
            if seen == limit == 1:
                assert audit['reason'] == 'cap_one'
            if key is None:
                if target is not None:
                    assert target == next(t for t, c in zip('ABCDE', accumulate(audit['support'])) if c > u)
            else:
                c = arm['challenges'][seen]
                assert [c['selection_index'], c['pair_key'], c['probe_target']] == [j, key, target]
                seen += 1
        assert seen == len(arm['challenges']) <= limit
    return row


def acquisition(arm, pair):
    """First-hit evidence is measured over the whole world, not the request window."""
    a, b = pair
    h, q = arm['first_hit_steps'], arm['decisions']
    ordered = h[a] is not None and h[b] is not None and h[a] < h[b]
    matches = [c for c in arm['challenges'] if c['pair'] == [a,b]]
    assert len(matches) <= 1
    direct, next_target = False, None
    if matches:
        j = matches[0]['selection_index']
        end = q[j+1][0] if j+1 < len(q) else arm['step_count']
        direct = h[a] is not None and q[j][0] < h[a] <= end
        assert matches[0]['ordered_pair_yield'] == ordered
        if direct and j+1 < len(q):
            assert h[a] == end
            next_target = q[j+1][2]
    return dict(worlds=1, actions=arm['step_count'], challenges=len(arm['challenges']),
                opens_A=int(q[0][2]=='A'), opens_C=int(q[0][2]=='C'), second_request=int(len(q)>1),
                focal=int(bool(matches)), focal_direct=int(direct), focal_order=int(bool(matches) and ordered),
                follows_blocker=int(next_target==b), follows_other=int(next_target not in (None,b)),
                follows_blocker_order=int(next_target==b and ordered),
                follows_other_order=int(next_target not in (None,b) and ordered),
                first_hit=int(h[a] is not None), order=int(ordered))


def paired(fits):
    from reduce_five import exact_interval
    return dict(by_fit=fits, delta=fmean(fits), interval=exact_interval(fits))


def summarize_fork(cells):
    out = {}
    for subset in ('first8', 'active'):
        rows = {key: value[:8] if subset=='first8' else value for key,value in cells.items()}
        totals = Counter()
        for values in rows.values():
            for c in values:
                totals.update(c)
        rates = {}
        for metric in ('order', 'focal', 'first_hit'):
            delta = [fmean(fmean(c['G_'+metric]-c['ES_'+metric] for c in rows[a,s])
                           for s in STREAMS) for a in PPO]
            rates[metric] = paired(delta)
        out[subset] = dict(counts=dict(totals), ordinary_first_minus_control=rates)
    return out


def read_fork(root, source, cells, table):
    done = protocol(root, source, 'fork')
    for s in STREAMS:
        values = []
        for index in range(1,41):
            _, old = source.fetch('P2', s, 'acq', index)
            if not active(old['before']['ES']):
                assert index > 8
                continue
            assert index == len(values)+1
            row = load(root, old, 'fork')
            for field in ('before','previous_history'):
                assert row[field]['G'] == row[field]['ES']
            es, g = row['arms']['ES'], row['arms']['G']
            suspended = row['previous_history']['ES'].get('A|C',{}).get('cooldown_until_world',0) >= index
            assert es['decisions'][0] == ([0,'00000','A',None] if suspended else [0,'00000','C','A|C'])
            assert g['decisions'][0] == [0,'00000','A',None]
            if suspended:
                assert all(g[k]==es[k] for k in ('decisions','actions','first_hit_steps'))
                assert row['after']['ES'] == row['after']['G'] and row['history']['ES']==row['history']['G']
            c = dict(ac_suspended=int(suspended), same_actions=int(es['actions']==g['actions']),
                     es_c_no_second=int(not suspended and len(es['decisions'])==1),
                     es_c_no_table=int(not suspended and es['first_hit_steps']['A'] is None))
            for name in ('ES','G'):
                for k,v in acquisition(row['arms'][name], 'BC').items():
                    c[name+'_'+k] = v
            for k in ('order','focal','first_hit'):
                c['G_only_'+k] = int(c['G_'+k] > c['ES_'+k])
                c['ES_only_'+k] = int(c['ES_'+k] > c['G_'+k])
                c['both_'+k] = int(c['ES_'+k] == c['G_'+k] == 1)
            values.append(c)
            table.append(dict(actor=source.actor, stream=s, ordinal=index, world=old['identity'][3], **c))
        assert len(values) == done['active_per_stream'][str(s)] >= 8
        cells[source.actor, s] = values
    assert done['acquisition_lanes'] == 2*sum(done['active_per_stream'].values())



def same_prefix(arms):
    """A common target/age and action history must not fork before a target change."""
    for a, b in combinations(arms.values(), 2):
        if a['actions'] == b['actions']:
            continue
        end = min(len(a['actions']),len(b['actions']))
        cut = next((i for i in range(end) if a['actions'][i] != b['actions'][i]), end)
        opening = lambda v: [x[:3] for x in v['decisions'] if x[0] <= cut]
        assert opening(a) != opening(b), 'Action discrepancy on a shared request history'


def read_panel(root, source, cells, table):
    from reduce_five import FOCAL, graph_stats
    protocol(root, source, 'panel')
    for p in RULES:
        for s in STREAMS:
            counts = {name:Counter() for name in variants(p)}
            maps = {name:[] for name in variants(p)}
            last = None
            for phase,size in [('acq',40),('eval',100)]:
                for index in range(1,size+1):
                    _, old = source.fetch(p,s,phase,index)
                    row = load(root,old,'panel')
                    same_prefix(row['arms'])
                    if last is None:
                        assert all(not h for h in row['previous_history'].values())
                        assert all(g == row['before']['ES'] for g in row['before'].values())
                    else:
                        assert row['before']==last['after'] and row['previous_history']==last['history']
                    if phase=='acq':
                        for name,arm in row['arms'].items():
                            counts[name].update(acquisition(arm,FOCAL[p]))
                        last=row
                    else:
                        for name,arm in row['arms'].items():
                            maps[name].append(arm['canonical_prefix_depth'])
            stream = {}
            for name in variants(p):
                result = graph_stats(last['after'][name],p)
                assert result['direction_full']==result['full31']==result['graph_exact']
                c = dict(counts[name],full=result['full31'],partial=result['direction_partial'],
                         unblock=result['wrong_edge_off'],R=fmean(maps[name])/5)
                assert c['worlds']==40 and c['full']==int(c['order']>=9)
                assert c['partial']==int(c['order']==8)
                assert c['unblock']==c['full']+c['partial']
                stream[name] = c, maps[name]
                table.append(dict(actor=source.actor, prior=p, stream=s, arm=name, **c))
            cells[p,source.actor,s] = stream


def summarize_panel(cells, fits):
    out = {}
    for p,rules in RULES.items():
        totals = {}
        for name in variants(p):
            cs = [cells[p,a,s][name][0] for a in fits for s in STREAMS]
            totals[name] = {k:(fmean if k=='R' else sum)(c[k] for c in cs) for k in cs[0]}
        contrasts = {r+'_one-'+r:{r+'_one':1, r:-1} for r in rules}
        contrasts.update({'G-ES':{'G':1,'ES':-1},'G_one-ES_one':{'G_one':1,'ES_one':-1},
                          'interaction':{'G_one':1,'ES_one':-1,'G':-1,'ES':1}})
        stats = {}
        for key,weights in contrasts.items():
            assert sum(weights.values())==0
            def diff(a, s, k):
                values = cells[p,a,s]
                if k=='R':
                    return fmean(sum(w*values[name][1][i] for name,w in weights.items())
                                 for i in range(100))/5
                return sum(w*values[name][0][k] for name,w in weights.items())
            stats[key] = {k:paired([fmean(diff(a,s,k) for s in STREAMS) for a in fits])
                          for k in ('R','full','partial','order','focal','focal_direct')}
        out[p] = dict(arms=totals,contrasts=stats)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root','records','out','five'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--mode', choices=('panel','fork'), required=True)
    parser.add_argument('--family', choices=('PPO','BC'), required=True)
    args = parser.parse_args()
    if not __debug__ or (args.mode=='fork' and args.family!='PPO'):
        parser.error('Run without -O. Fork requires PPO.')
    sys.path.insert(0,str(args.five.resolve(strict=True)))
    fits = PPO if args.family=='PPO' else BC
    cells, table = {}, []
    bank = None
    with ZipFile(args.records) as z:
        for actor in fits:
            source = Reference(z, actor)
            if bank is None:
                bank = source.bank
            assert bank == source.bank
            root = args.root/'formal'/args.mode/str(actor)
            (read_fork if args.mode=='fork' else read_panel)(root,source,cells,table)
            print('verified',actor,flush=True)
    summary = summarize_fork(cells) if args.mode=='fork' else summarize_panel(cells,fits)
    args.out.mkdir(parents=True,exist_ok=True)
    prefix = args.out/f'{args.mode}_{args.family}'
    with prefix.with_suffix('.json').open('w',encoding='utf8') as f:
        json.dump(dict(mode=args.mode, family=args.family, actors=fits, streams=STREAMS,
                       results=summary),f,indent=2,allow_nan=False)
        f.write('\n')
    with prefix.with_suffix('.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f, list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(args.mode,args.family,len(table),'rows')


if __name__ == '__main__':
    main()
