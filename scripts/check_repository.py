"""Finite offline repository checks; never execute policy runners or download assets.

Author: Yanqi Li
"""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import re
import subprocess
import sys
import unittest
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
SELECTOR = ('code/experiments/alpagd_rl/formal_20260810/'
            'pc3_v18_discriminating_selector_baselines/test_selector_rules.py')
TEST_FILES = ('code/tests/test_provider.py', 'revision/test_reproduce.py',
              'revision/final/test_reproduce.py', 'revision/test_download_assets.py')
INTERVENTION_TESTS = (
    ('timing/test_timing.py', '--five', 'code/r2/five'),
    ('channels/test_channels.py',),
    ('request2/test_request2.py',),
    ('transfer/test_transfer.py',),
    ('transfer/test_edge.py',),
)


def tracked_files():
    result = subprocess.run(['git', 'ls-files', '-z'], cwd=ROOT,
                            check=True, capture_output=True)
    return [ROOT / name for name in result.stdout.decode('utf-8').split('\0') if name]


def static_checks():
    """Parse tracked Python without importing it; check local documentation targets.

    External URLs and fragments are deliberately not fetched or validated. Markdown
    links in archived source snapshots are outside the maintained-doc allowlist.
    """
    files = tracked_files()
    forbidden = {'.env', '.venv', 'checkpoints', 'release_assets', 'outputs',
                 '__pycache__', 'reproduction_revision'}
    suffixes = {'.pt', '.pth', '.ckpt', '.safetensors', '.pyc'}
    for path in files:
        relative = path.relative_to(ROOT)
        if forbidden.intersection(relative.parts) or path.suffix in suffixes:
            raise ValueError(f'Excluded runtime artifact tracked: {relative}')
        if path.suffix == '.py':
            ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(relative))
    docs = [ROOT / name for name in ('README.md', 'code/README.md',
            'code/r2/README.md', 'code/r2/replication/README.md',
            'code/r2/interventions/README.md', 'code/r2/interventions/opportunity/README.md',
            'code/r2/replication/teacher_coverage_extension/RUN.md',
            'code/r2/replication/recipe_audit/README.md', 'code/r2/five/ANALYSIS.md', 'code/r2/native22/portable/README.md',
            'data/README.md', 'figures/README.md', 'revision/README.md',
            'revision/final/README.md', 'revision/PAPER_MAP.md', 'DATA_LICENSE.md')]
    for doc in docs:
        for target in re.findall(r'!?\[[^\]]*\]\(([^\s)]+)\)', doc.read_text(encoding='utf-8')):
            url = urlsplit(target.strip('<>'))
            if url.scheme or url.netloc or not url.path:
                continue
            resolved = (doc.parent / unquote(url.path)).resolve()
            if not resolved.is_relative_to(ROOT) or not resolved.exists():
                raise ValueError(f'Broken local link in {doc.relative_to(ROOT)}: {target}')
    print(f'Static checks passed: {len(files)} tracked files; {len(docs)} maintained guides.', flush=True)


def load_module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def unit_checks():
    suite = unittest.TestSuite()
    loader = unittest.TestLoader()
    for index, relative in enumerate(TEST_FILES):
        suite.addTests(loader.loadTestsFromModule(load_module(f'offline_tests_{index}', relative)))
    module = load_module('offline_selector_tests', SELECTOR)
    tests = sorted(name for name in vars(module) if name.startswith('test_'))
    if len(tests) != 4:
        raise ValueError('Expected exactly four selector-rule tests; review explicit suite')
    for name in tests:
        suite.addTest(unittest.FunctionTestCase(getattr(module, name)))
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    for script, *args in INTERVENTION_TESTS:
        path = ROOT / 'code/r2/interventions' / script
        subprocess.run([sys.executable, '-B', str(path), *args], cwd=ROOT, check=True)


def main():
    static_checks()
    unit_checks()
    # Only saved-record analyses: the first writes beneath ignored outputs/.
    for script in ('analysis/reproduce.py', 'revision/final/reproduce.py'):
        subprocess.run([sys.executable, '-B', str(ROOT / script)], cwd=ROOT, check=True)
    print('Offline checks passed (no policy execution, API calls, or release downloads).')


if __name__ == '__main__':
    main()
