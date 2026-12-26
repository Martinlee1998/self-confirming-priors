"""Compare correct (O) and fixed reversed (F) orders on the matched PPO tests.

python code/r2/five/deep_swap_progress.py path/to/Five_target_records.zip
"""
import argparse
import json
from zipfile import ZipFile


ROOT = 'code/r2/five/results/formal/full'
FITS = range(2026081911, 2026081915)
STREAMS = (301, 302)
SWAPS = ('CD', 'DE')


def depth(arm, name):
    hits = [arm['first_hit_steps'][g] is not None for g in 'ABCDE']
    n = sum(hits)
    if (hits != sorted(hits, reverse=True) or n != arm['canonical_prefix_depth']
            or n / 5 != arm['R']):
        raise ValueError(f'Inconsistent achievement prefix or progress: {name}')
    return n


def paired_depths(archive):
    names = archive.namelist()
    starts = {}
    pairs = {swap: [] for swap in SWAPS}
    for stream in STREAMS:
        for fit in FITS:
            records = {}
            for swap in SWAPS:
                prefix = f'{ROOT}/{fit}/{swap}_{stream}/eval_'
                for name in names:
                    if not name.startswith(prefix) or not name.endswith('.json'):
                        continue
                    world = int(name[len(prefix):-5])
                    row = json.loads(archive.read(name))
                    if row['phase'] != 'eval' or row['identity'] != [swap, fit, stream, world]:
                        raise ValueError(f'Unexpected test identity: {name}')
                    start = row['start_digest']
                    if not start or starts.setdefault(world, (stream, start)) != (stream, start):
                        raise ValueError(f'Inconsistent test start: {name}')
                    if (swap, world) in records:
                        raise ValueError(f'Duplicate test record: {name}')
                    o, f = row['arms']['O'], row['arms']['F']
                    records[swap, world] = o
                    pairs[swap].append((depth(o, name), depth(f, name)))
            worlds = {world for _, world in records}
            if len(worlds) != 100 or len(records) != 200:
                raise ValueError(f'Incomplete CD/DE test bank: fit {fit}, stream {stream}')
            for world in worlds:
                if records['CD', world] != records['DE', world]:
                    raise ValueError(f'Inconsistent O record: fit {fit}, world {world}')
    if len(starts) != 200:
        raise ValueError('Expected the same 200 test maps across all four fits')
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', help='Five_target_records.zip')
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        pairs = paired_depths(archive)
    print('Pair: PPO fit x stream x map (4 x 2 x 100). CD and DE share starts and O records.')
    print('Swap  Pairs  O_C  F_C  O_D  F_D  R_changed  Mean_R(O)  Mean_R(F)  Mean_R(O-F)')
    for swap, rows in pairs.items():
        o, f = zip(*rows)
        n = len(rows)
        counts = [sum(d >= k for d in arm) for k in (3, 4) for arm in (o, f)]
        changed = sum(a != b for a, b in rows)
        means = [v / (5 * n) for v in (sum(o), sum(f), sum(o) - sum(f))]
        print(f'{swap:4} {n:6}', *(f'{c:4}' for c in counts), f'{changed:10}',
              *(f'{m:10.4f}' for m in means))


if __name__ == '__main__':
    main()
