"""Classify native ES and ordinary-first challenges using Crafter's action checks."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import gzip
from itertools import product
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ORIGINAL = (41101001, 41101002)
REPLICATION = range(41101003, 41101011)
BANKS = {'A': (42010000, 42012000), 'E': (42410000,), 'replication': (42410000, 42510000)}
OUTCOMES = ('probe_first', 'blocker_first', 'tie', 'probe_only', 'blocker_only', 'neither')
TOTALS = ('worlds', 'challenges', 'direct', 'other', 'probe_first', 'direct_probe_first', 'direct_blocker_first', 'only_direct_candidates')


def requirements():
    with Path(__file__).with_name('direct_requirements.csv').open(newline='', encoding='utf8') as f:
        entries = list(csv.DictReader(f))
    actions = {r['target']: int(r['action_id']) if r['action_id'] else None for r in entries}
    parents = {r['target']: set(r['requires_all'].split(';')) - {''} for r in entries}
    if len(entries) != 22 or len(parents) != 22 or sum(map(len, parents.values())) != 29:
        raise ValueError('Expected all 22 achievements and 29 direct requirements')
    if any(not sources <= actions.keys() or target in sources for target, sources in parents.items()):
        raise ValueError('Unknown or self prerequisite')
    return actions, parents


@contextmanager
def source(path):
    """Read members in place, without extracting archives."""
    if path.is_dir():
        yield path
    else:
        with ZipFile(path) as z:
            yield z


def read(root, member):
    stream = root.open(str(member)) if isinstance(root, ZipFile) else (root / member).open('rb')
    with stream, gzip.GzipFile(fileobj=stream) as records:
        for line in records:
            yield json.loads(line)


def replication_dirs(root):
    if isinstance(root, ZipFile):
        starts = [PurePosixPath(n).parent for n in root.namelist()
                  if PurePosixPath(n).name == 'acq_001.jsonl.gz']
    else:
        starts = [p.parent.relative_to(root) for p in root.rglob('acq_001.jsonl.gz')]
    found = {}
    for folder in starts:
        row = next(read(root, folder / 'acq_001.jsonl.gz'))
        fit = row.get('fit')
        if 'acq_bank' not in row or fit not in REPLICATION:
            continue
        if fit in found:
            raise ValueError(f'Duplicate replication fit {fit}')
        found[fit] = folder
    if set(found) != set(REPLICATION):
        raise ValueError(f'Expected all eight replication fits; found {sorted(found)}')
    return found


def selected(root, folder, cohort, fit, rules):
    streams = range(2 if cohort == 'A' else 1)
    banks = range(2 if cohort == 'replication' else 1)
    slots = ['1', '2', '3'] + [f'pro_{i}' for i in range(1, 4 if cohort == 'A' else 7)]
    for k in range(1, 65):
        expected = set(product(slots, streams, banks, rules))
        for r in read(root, folder / f'acq_{k:03d}.jsonl.gz'):
            if cohort != 'replication' and r['initialization'] != 'projected':
                continue
            arm = r['arm']
            if arm not in rules:
                continue
            bank = r['acq_bank'] if cohort == 'replication' else 0
            slot, stream = r['proposal'], r['stream']
            key = slot, stream, bank, arm
            if key not in expected:
                raise ValueError(f'{cohort} {fit} world {k}: unexpected or duplicate {key}')
            expected.remove(key)
            seed = BANKS[cohort][stream if cohort == 'A' else bank] + k - 1
            if (r['phase'], r['fit'], r['ordinal'], r['seed']) != ('acquisition', fit, k, seed):
                raise ValueError(f'{cohort} {fit} world {k}: acquisition identity mismatch')
            yield (cohort, bank, arm.split('_')[0], fit), r
        if expected:
            raise ValueError(f'{cohort} {fit} world {k}: missing {sorted(expected)}')


def classify(a, b):
    if a is None:
        return 'neither' if b is None else 'blocker_only'
    if b is None:
        return 'probe_only'
    if a == b:
        return 'tie'
    return 'probe_first' if a < b else 'blocker_first'


def collect(rows, actions, parents, fits, pairs):
    for key, r in rows:
        hits, ds = r['first_hit_steps'], r['decisions']
        where = (key, r['proposal'], r['seed'])
        if set(ds[0]['mask']) != actions.keys() or any(ds[0]['mask'].values()):
            raise ValueError(f'Expected an empty native start at {where}')
        for goal, step in hits.items():
            if not 1 <= step <= len(r['actions']):
                raise ValueError(f'Bad first-hit step for {goal} at {where}')
            if actions[goal] is not None and r['actions'][step - 1] != actions[goal]:
                raise ValueError(f'Unexpected action for {goal} at {where}')
            if any(hits.get(src, step) >= step for src in parents[goal]):
                raise ValueError(f'Missing or non-strict prerequisite of {goal} at {where}')
        stats = fits[key]
        stats['worlds'] += 1
        probes = [d for d in ds if d['probe']]
        if key[2] == 'G' and ds[0]['probe']:
            raise ValueError(f'G challenged on the first request at {where}')
        for d, credit in zip(probes, r['ES_pair_credits'], strict=True):
            p = d['probe']
            j, i = p['probe_target'], p['blocker']
            if (j != d['target'] or d['mask'][j] or d['mask'][i]
                    or credit['pair_key'] != '|'.join(sorted([j, i]))):
                raise ValueError(f'Unexpected challenge at {where}')
            outcome = classify(hits.get(j), hits.get(i))
            if credit['discriminating'] != (outcome == 'probe_first'):
                raise ValueError(f'First-hit order disagrees with challenge record at {where}')
            group = 'direct' if i in parents[j] else 'other'
            options = {(c['probe_target'],c['blocker']) for c in d['candidates']}
            if (j,i) not in options:
                raise ValueError(f'Probe absent from eligible candidates at {where}')
            stats['only_direct_candidates'] += int(all(b in parents[t] for t,b in options))
            stats['direct_blocker_first'] += int(group=='direct' and outcome=='blocker_first')
            stats['challenges'] += 1
            stats[group] += 1
            if outcome == 'probe_first':
                stats['probe_first'] += 1
                stats['direct_probe_first'] += int(group == 'direct')
            pairs[key[:3] + (i, j, group)][outcome] += 1


def write(path, keys, cols, groups):
    with path.open('w', encoding='utf8', newline='') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow((*keys, *cols))
        for k, counts in sorted(groups.items()):
            out.writerow((*k, *(counts[col] for col in cols)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ae', type=Path, help='AE numerical control ZIP or extracted root')
    p.add_argument('--native', type=Path, help='Native22_records ZIP or extracted root')
    p.add_argument('--cross', type=Path, help='ZIP or directory holding all eight cross22 acquisitions')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if bool(a.ae) != bool(a.native) or not (a.ae or a.cross):
        p.error('supply --ae and --native together, --cross, or all three')
    actions, parents = requirements()
    fits, pairs = defaultdict(Counter), defaultdict(Counter)
    if a.ae:
        with source(a.ae) as ae, source(a.native) as native:
            prefix = PurePosixPath('native22')
            if isinstance(native, Path) and (native / 'E_41101001').is_dir():
                prefix = PurePosixPath('.')
            for c, fit in product(('A', 'E'), ORIGINAL):
                folder = PurePosixPath(f'numerical_control/formal_{c}/{fit}')
                collect(selected(ae, folder, c, fit, ['ES_paired']), actions, parents, fits, pairs)
                folder = prefix / f'{c}_{fit}'
                collect(selected(native, folder, c, fit, ['G_paired']), actions, parents, fits, pairs)
    if a.cross:
        with source(a.cross) as cross:
            for fit, folder in replication_dirs(cross).items():
                data = selected(cross, folder, 'replication', fit, ['ES_paired', 'G_paired'])
                collect(data, actions, parents, fits, pairs)
    summary = defaultdict(Counter)
    for key, counts in fits.items():
        summary[key[:3]].update(counts)
    a.out.mkdir(parents=True, exist_ok=True)
    keys = ('cohort', 'acq_bank', 'rule')
    write(a.out/'summary.csv', keys, TOTALS, summary)
    write(a.out/'by_fit.csv', (*keys, 'fit'), TOTALS, fits)
    write(a.out/'by_pair.csv', (*keys, 'blocker', 'probe', 'class'), OUTCOMES, pairs)


if __name__ == '__main__':
    main()
