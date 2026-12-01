"""Check new hard-label claims against the earlier stable native scripted trajectories.

Usage: python check_fresh_hard_edges.py <new-cohort-analysis.json> <stable-bank-dir>
Only reads these two inputs. An execution from another proposal can refute
necessity in the same game, but cannot measure repair of the new proposal.
"""
from collections import Counter
from pathlib import Path
import argparse
import json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cohort', type=Path)
    p.add_argument('bank', type=Path)
    args = p.parse_args()
    cohort = json.loads(args.cohort.read_text(encoding='utf-8'))
    assert cohort['complete'] and cohort['planned_slots'] == len(cohort['slots'])
    by_slot = {
        s['id']: {(e['from_achievement'], e['to_achievement'])
                  for e in s['parsed_prior']['edge_priors']
                  if e['edge_type'] == 'hard_prerequisite'}
        for s in cohort['slots'] if s['eligible']
    }
    pairs = set().union(*by_slot.values())
    maps, first_example = set(), {}
    events, violations = Counter(), Counter()
    episodes = 0
    for file in sorted(args.bank.rglob('*.jsonl')):
        if file.name not in ('acquisition.jsonl', 'evaluation.jsonl'):
            continue
        with file.open(encoding='utf-8') as records:
            for line_no, line in enumerate(records, 1):
                row = json.loads(line)
                episodes += 1
                maps.add(row['seed'])
                first = {}
                for step in row['trace']:
                    for event in step['first_hits']:
                        assert event not in first
                        first[event] = step['step']
                assert all(bool(x) == (k in first) for k, x in row['counts'].items())
                events.update(first.keys())
                for source, target in pairs:
                    if target in first and (source not in first or first[source] >= first[target]):
                        violations[source, target] += 1
                        first_example.setdefault((source, target), [str(file.relative_to(args.bank)),
                            line_no, row['seed'], first.get(source), first[target]])
    assert episodes > 0 and pairs
    names = lambda pairs: [' -> '.join(pair) for pair in sorted(pairs)]
    missing = {}
    for slot in cohort['slots']:
        if not slot['eligible']:
            continue
        entries = {(e['from_achievement'], e['to_achievement'])
                   for e in slot['parsed_prior']['edge_priors']}
        missing[slot['id']] = names(pairs - entries)
    out = dict(episodes=episodes, maps=len(maps), unique_hard_edges=len(pairs),
               hard_edges_by_slot={key: len(edges) for key, edges in by_slot.items()},
               absent_union_hard_pairs_by_slot=missing,
               edges_with_observed_target=sum(events[t] > 0 for _, t in pairs),
               target_hit_episodes={t: events[t] for t in sorted({t for _, t in pairs})},
               contradicted_by_slot={key: names(edges & violations.keys()) for key, edges in by_slot.items()},
               violation_counts={' -> '.join(k): v for k, v in violations.items()},
               first_examples={' -> '.join(k): v for k, v in first_example.items()})
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
