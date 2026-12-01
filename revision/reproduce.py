"""Recompute archived results offline. Python 3.10+, standard library only."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
SUITES = {'ae': 'ae_corrected', 'b': 'b_corrected', 'c': 'bc_original',
          'd': 'd_timeout', 'round2': 'round2', 'round3': 'round3'}


def extended(path):
    value = str(path.resolve())
    if os.name == 'nt' and not value.startswith('\\\\?\\'):
        value = ('\\\\?\\UNC\\' + value[2:]) if value.startswith('\\\\') else '\\\\?\\' + value
    return Path(value)


def extract(archive_path, destination):
    """Create a fresh extraction; reject unsafe or duplicate archive members."""
    destination.mkdir(parents=True, exist_ok=False)
    root = extended(destination)
    seen = set()
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            part = PurePosixPath(member.filename)
            key = member.filename.casefold() if os.name == 'nt' else member.filename
            if (part.is_absolute() or '..' in part.parts or ':' in member.filename
                    or '\\' in member.filename or key in seen
                    or stat.S_ISLNK(member.external_attr >> 16)):
                raise ValueError(f'Unsafe archive member: {member.filename}')
            seen.add(key)
            target = root.joinpath(*part.parts)
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as src, target.open('xb') as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)


def run_suite(suite, tree, out):
    commands = []
    env = dict(os.environ, PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1')

    def run(cwd, *arguments):
        command = [sys.executable, '-B', *map(str, arguments)]
        logs = tree.parent / 'logs'
        logs.mkdir(exist_ok=True)
        logfile = logs / f'{len(commands)+1:02d}_{Path(arguments[0]).stem}.log'
        print(f'Running {arguments[0]} (log: {logfile})', flush=True)
        with logfile.open('w', encoding='utf8') as log:
            result = subprocess.run(command, cwd=cwd, env=env, stdout=log,
                                    stderr=subprocess.STDOUT)
        if result.returncode:
            print('\n'.join(logfile.read_text(encoding='utf8', errors='replace').splitlines()[-20:]))
            result.check_returncode()
        commands.append({'cwd': str(cwd), 'argv': command, 'log': str(logfile)})

    if suite == 'ae':
        run(tree, 'verification/reproduce_ae_numerical_control.py', '--tree', tree, '--out', out)
    elif suite == 'b':
        run(tree, 'verification/reproduce_b_offline.py', tree,
            '--outputs', tree / 'verification/B_control_output_map.json',
            '--work', out, '--receipt', out / 'reproduction.json')
    elif suite == 'c':
        out.mkdir()
        for panel, continued, name in [('timing', False, 'request_timing'),
                                       ('dev', False, 'development'),
                                       ('dev', True, 'continued_development')]:
            args = ['experiments/request_timing/reduce.py', panel,
                    'experiments/request_timing', '--complete', '--out', out / f'{name}.json']
            if continued:
                args.append('--continued')
            run(tree, *args)
    elif suite == 'd':
        out.mkdir()
        run(tree, 'verification/audit_timeout_endpoints.py', 'timeout_validation',
            '--out', out / 'endpoints_reproduced.json')
    elif suite == 'round2':
        out.mkdir()
        run(tree / 'revision_neucom_20261119_round2', 'packaging/offline_replay.py')
    elif suite == 'round3':
        out.mkdir()
        cwd = tree / 'revision_neucom_20261120_round3'
        run(cwd, 'experiments/matched_comparators/reduce.py',
            'experiments/matched_comparators/formal', '--out', out / 'matched_rebuilt.json')
        run(cwd, 'experiments/natural_omission/reduce.py',
            'experiments/natural_omission/formal', 'experiments/api_cohort/parsed/pro_2.json')
    return commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=['list', 'all', *SUITES], default='list')
    parser.add_argument('--assets-dir', type=Path, default=HERE.parents[1] / 'release_assets')
    parser.add_argument('--work-dir', type=Path, default=HERE.parents[1] / 'reproduction_revision')
    args = parser.parse_args()
    if sys.flags.optimize:
        parser.error('Do not use -O: the reducers use scientific consistency assertions.')
    manifest = json.loads((HERE / 'assets.json').read_text(encoding='utf8'))
    assets = {item['id']: item for item in manifest['assets']}
    if args.suite == 'list':
        for suite, key in SUITES.items():
            print(f'{suite:8s} {assets[key]["filename"]}')
        print('all      ae + b + c + d (current incremental results)')
        return
    selected = ['ae', 'b', 'c', 'd'] if args.suite == 'all' else [args.suite]
    work = args.work_dir.resolve()
    repo = HERE.parent.resolve()
    if work.is_relative_to(repo) or repo.is_relative_to(work):
        parser.error('Use a fresh work directory outside the Git tree.')
    if work.exists():
        parser.error(f'Work directory already exists; choose a new one: {work}')
    for suite in selected:
        item = assets[SUITES[suite]]
        source = args.assets_dir.resolve() / item['filename']
        if not source.is_file():
            parser.error(f'Missing local asset: {source}')
        if source.stat().st_size != item['bytes']:
            parser.error(f'Asset size differs from the release manifest: {source}')
        checksum = hashlib.sha256()
        with source.open('rb') as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                checksum.update(block)
        if checksum.hexdigest() != item['sha256']:
            parser.error(f'Asset checksum differs from the release manifest: {source}')
    work.mkdir(parents=True, exist_ok=False)
    receipt = {'suites': {}, 'policy_executions': 0, 'provider_calls': 0}
    for suite in selected:
        asset = assets[SUITES[suite]]
        tree = work / suite / 'evidence'
        out = work / suite / 'outputs'
        print(f'Extracting {asset["filename"]} into {tree}', flush=True)
        extract(args.assets_dir.resolve() / asset['filename'], tree)
        commands = run_suite(suite, tree, out)
        receipt['suites'][suite] = {'archive': asset['filename'], 'commands': commands, 'exit_code': 0}
        (work / 'reproduction_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf8')
        print(f'Completed {suite}', flush=True)
    print(f'Offline reproduction complete: {work}', flush=True)


if __name__ == '__main__':
    main()
