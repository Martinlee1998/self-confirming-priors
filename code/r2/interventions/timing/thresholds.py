"""First passages in the confirmation panel (acquisition only).

The two milestones are the tie after eight forward observations and activation
after nine, starting from (1, 9) with no reverse observations. A hit belongs to
the request in progress when it occurs, including the last step of that request.
A challenge anywhere in a world need not have supplied the first hit.
"""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path


GROUPS = {'PPO': range(2026081911, 2026081915), 'BC': range(29001103, 29001107),
          'newBC': range(29001107, 29001111)}
RULES = {'CD': ('G', 'Delay2'), 'DE': ('Delay3',)}
STREAMS = (851, 852)


def hit_request(arm, hit):
    """Identify the active request by its last decision strictly before the hit."""
    assert 0 < hit <= arm['step_count']
    _, _, target, key = next(q for q in reversed(arm['decisions']) if q[0] < hit)
    assert target is not None
    return ('ordinary' if key is None else 'challenge') + ':' + target


def count(graph, pair, n):
    i, j = map('ABCDE'.index, pair)
    for pos, forward, backward in ((5*i+j, 1+n, 9), (5*j+i, 9, 1+n)):
        assert graph['alpha'][pos] == forward and graph['beta'][pos] == backward


def trace(rows, pair, name):
    a, b = pair
    observations = []
    challenges = with_order = 0
    for row in rows:
        count(row['before'][name], pair, len(observations))
        arm = row['arms'][name]
        x, y = (arm['first_hit_steps'][t] for t in pair)
        ordered = x is not None and y is not None and x < y
        assert x is None or y is None or ordered
        probes = [c for c in arm['challenges'] if c['pair'] == [a, b]]
        if probes:
            assert len(probes) == 1 and probes[0]['ordered_pair_yield'] == ordered
            challenges += 1
            with_order += int(ordered)
        if ordered:
            observations.append(dict(world=row['ordinal'], map_id=row['identity'][-1],
                                     first=hit_request(arm, x), second=hit_request(arm, y)))
        count(row['after'][name], pair, len(observations))

    # A different goal was requested when the earlier member was first hit.
    incidental = [o['world'] for o in observations[:8] if o['first'].split(':')[1] != a]
    return dict(orders=len(observations), pair_challenges=challenges,
                orders_with_pair_challenge=with_order,
                incidental_first_in_first_eight=incidental,
                eighth=observations[7] if len(observations) >= 8 else None,
                ninth=observations[8] if len(observations) >= 9 else None,
                orders_after_repair=len(observations[9:]))


def read_graph(root, pair, actor, stream, bank):
    entries = bank[f'P2_{stream}']['acq']
    assert len(entries) == len({e['world'] for e in entries}) == 40
    rows = []
    for i, entry in enumerate(entries, 1):
        world = entry['world']
        path = root/str(actor)/f'{pair}_{stream}'/f'acq_{world}.json'
        row = json.loads(path.read_bytes())
        assert row['mode'] == 'confirm' and row['schema'] == 'five-confirm-v1'
        assert row['identity'] == [pair, actor, stream, world]
        assert (row['phase'], row['ordinal'], row['start_digest']) == ('acq', i, entry['digest'])
        rows.append(row)
    return rows


def compare(rows, actor, stream, pair, rule):
    one = rule + '_one'
    same = all(r['arms'][rule][k] == r['arms'][one][k]
               for r in rows for k in ('actions', 'decisions', 'first_hit_steps'))
    return dict(actor=actor, stream=stream, identical_paths=same,
                cap3=trace(rows, pair, rule), cap1=trace(rows, pair, one))


def summarize(graphs):
    totals = {}
    for cap in ('cap3', 'cap1'):
        arms = [g[cap] for g in graphs]
        ninth = [arm['ninth'] for arm in arms if arm['ninth']]
        totals[cap] = dict(orders=sum(a['orders'] for a in arms),
                           unblocked=sum(a['eighth'] is not None for a in arms),
                           repaired=len(ninth),
                           orders_after_repair=sum(a['orders_after_repair'] for a in arms),
                           ninth_requests=Counter(o['first'] + '/' + o['second'] for o in ninth))
    timing = Counter()
    for g in graphs:
        e3, e1 = (g[cap]['eighth'] for cap in ('cap3', 'cap1'))
        if e3 and e1:
            delta = e1['world'] - e3['world']
            timing['earlier' if delta < 0 else 'later' if delta > 0 else 'same'] += 1
        else:
            timing['cap3_only' if e3 else 'cap1_only' if e1 else 'neither'] += 1
    return dict(identical_paths=all(g['identical_paths'] for g in graphs),
                cap1_eighth_vs_cap3=timing, totals=totals, graphs=graphs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Directory containing formal/confirm')
    parser.add_argument('--out', type=Path, required=True, help='Output JSON file')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O.')
    root = args.root/'formal'/'confirm'
    bank = json.loads((root/'bank.json').read_bytes())
    results = {}
    for group, actors in GROUPS.items():
        results[group] = {}
        for pair, rules in RULES.items():
            panel = {rule: [] for rule in rules}
            for actor, stream in product(actors, STREAMS):
                rows = read_graph(root, pair, actor, stream, bank)
                for rule in rules:
                    panel[rule].append(compare(rows, actor, stream, pair, rule))
            results[group][pair] = {k: summarize(v) for k, v in panel.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
