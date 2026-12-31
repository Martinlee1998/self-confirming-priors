"""Score the four new fits separately from the original two imitation policies."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--five', type=Path, required=True, help='Directory containing reduce_five.py')
    p.add_argument('--root', type=Path, required=True, help='Results directory passed to evaluate_bc.py')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if not __debug__:
        p.error('Run without -O')
    sys.path.insert(0, str(args.five.resolve(strict=True)))
    import reduce_five as r

    actors = tuple(range(29001103, 29001107))
    streams = (301, 302)
    priors = ('P1', 'P2', 'CD', 'DE')
    values = {p: ({}, {}) for p in priors}
    matches = defaultdict(Counter)
    rows = []
    bank = None
    for actor in actors:
        root = args.root / 'formal/full' / str(actor)
        done = r.read(root / 'complete.json')
        assert done['actor'] == actor and not done['smoke'] and done['suite'] == 'full'
        assert done['contexts'] == [[p, s] for p in priors for s in streams]
        assert r.read(root / 'protocol.json')['width'] == 32
        if bank is None:
            bank = r.read(root / 'bank.json')
        assert r.read(root / 'bank.json') == bank
        for prior in priors:
            metrics, scores = values[prior]
            for stream in streams:
                name = f'{prior}_{stream}'
                if prior in ('CD', 'DE'):
                    assert bank[name] == bank[f'P2_{stream}']
                stats, samples = r.chain('full', root/name, prior, actor, stream, bank[name], {}, {}, matches)
                assert set(stats) == {'O', 'F', 'N', 'ES', 'G', 'Delay2', 'Delay3'}
                metrics[actor, stream], scores[actor, stream] = stats, samples
                rows.extend(dict(prior=prior, actor=actor, stream=stream, arm=arm, **fields)
                            for arm, fields in stats.items())

    results = {}
    for prior in priors:
        block = r.report('BC4', actors, streams, *values[prior], 'full')
        for contrast in block['contrasts'].values():
            for item in (contrast, *contrast['paired_secondary'].values()):
                item['fit_interval'] = r.exact_interval(item['fit'])
        results[prior] = block
        print(prior, 'G - ES:', block['contrasts']['G-ES']['fit'])
    results['schedule_agreement'] = matches
    args.out.mkdir(parents=True, exist_ok=True)
    r.save(args.out, 'full', 'BC4', results)
    with (args.out / 'full_BC4_runs.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
