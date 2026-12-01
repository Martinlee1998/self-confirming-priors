"""Reproduce five offline reducer families from a fresh supplemental extraction.

Never imports inference/runtime code, historical raw, or simulator modules.
Outputs are written only to a new directory outside the extracted evidence.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def ledger_hash(path):
    h = hashlib.sha256()
    count = 0
    with gzip.open(path, 'rb') as handle:
        for line in handle:
            h.update(line.rstrip(b'\r\n') + b'\n')
            count += 1
    return count, h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tree', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    tree = a.tree.resolve(strict=True)
    out = a.out.resolve()
    require(not out.exists() and not out.is_relative_to(tree) and not tree.is_relative_to(out),
            'Use a fresh output directory outside the extracted evidence tree')
    require(not sys.flags.optimize, 'Scientific assertions must remain enabled')
    out.mkdir(parents=True, exist_ok=False)
    verification = tree / 'verification'
    compared = []

    def run(script, *args):
        subprocess.run([sys.executable, '-B', str(verification / script), *map(str, args)], check=True)

    def compare(name):
        require(read(out / name) == read(verification / name), 'Offline JSON mismatch: ' + name)
        compared.append(name)

    for wave in ('A', 'E'):
        formal = tree / f'numerical_control/formal_{wave}'
        lock = tree / ('type_increment/lock.json' if wave == 'A' else 'api_validation/evaluation_lock.json')
        proposals = tree / ('type_increment/parsed' if wave == 'A' else 'api_validation/parsed')
        independent = f'{wave}_control_independent.json'
        coupling = f'{wave}_control_all_prefix_coupling.json'
        divergence = f'{wave}_control_first_divergence.json'
        comparison = f'{wave}_control_comparison.json'
        run('audit_native_increment.py', '--formal', formal, '--lock', lock,
            '--proposals', proposals, '--out', out / independent)
        compare(independent)
        if wave == 'A':
            descriptor = 'A_control_raw_description.json'
            run('describe_A_control.py', formal, out / independent, '--out', out / descriptor)
            compare(descriptor)
        else:
            descriptor = 'E_control_raw_description.json'
            run('describe_E_raw.py', formal, '--out', out / descriptor)
            compare(descriptor)
            expected_arms = defaultdict(Counter)
            for phase, field in (('acquisition', 'acquisition'), ('frozen', 'evaluation')):
                for cell in read(out / independent)[field]:
                    key = phase, cell['key'][3], cell['key'][4]
                    expected_arms[key].update(episodes=cell['n'], actions=cell['actions'],
                                              coverage=cell['coverage'], cow=cell['cow'])
            for arm in read(out / descriptor)['arms']:
                key = arm['phase'], arm['mode'], arm['arm']
                require(all(arm[k] == v for k, v in expected_arms.pop(key).items()),
                        'E descriptive counts disagree with independent audit')
            require(not expected_arms, 'Missing E descriptive arm')
        run('audit_exact_prefix_coupling.py', formal, '--expected-episodes',
            75264 if wave == 'A' else 16128, '--out', out / coupling)
        compare(coupling)
        if wave == 'A':
            ledger = 'A_control_first_divergence_pairs.jsonl.gz'
            run('A_first_divergence.py', formal, lock, out / independent,
                '--out', out / divergence, '--ledger', out / ledger)
            require(ledger_hash(out / ledger) == ledger_hash(verification / ledger), 'A ledger mismatch')
        else:
            run('E_corrected_first_divergence.py', formal, out / independent, '--out', out / divergence)
        compare(divergence)
        run('compare_ae_control.py', verification / f'{wave}_independent_final.json',
            out / independent, out / coupling, '--out', out / comparison)
        compare(comparison)
    result = dict(verified=True, five_offline_reducer_families_reproduced=True,
                  json_outputs_compared=compared, A_pair_ledger_canonical_content_matches=True,
                  policy_executions=0, environment_resets=0, provider_calls=0)
    with (out / 'OFFLINE_REPRODUCTION.json').open('x', encoding='utf8') as handle:
        json.dump(result, handle, indent=2)
        handle.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
