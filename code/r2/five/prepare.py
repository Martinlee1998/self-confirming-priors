"""Build the execution tree from the public D and matched-comparator archives."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile
import sys

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
sys.path.append(str(CODE))
import frozen_five


def archives(folder):
    index = CODE.parent / 'revision/assets.json'
    entries = {e['id']: e for e in json.loads(index.read_bytes())['assets']}
    for key in ('d_timeout', 'round3'):
        spec = entries[key]
        path = folder / spec['filename']
        with path.open('rb') as f:
            digest = sha256()
            for block in iter(lambda:f.read(1024*1024),b''):
                digest.update(block)
        if digest.hexdigest() != spec['sha256']:
            raise ValueError(f'Archive mismatch: {path}')
        yield path


def prepare(folder, root):
    d_path, matched = archives(folder)
    root.mkdir(parents=True,exist_ok=False)

    def save(relative, payload):
        dst = (root / relative).resolve()
        if not dst.is_relative_to(root):
            raise ValueError(relative)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open('xb') as f:
            f.write(payload)

    dt = Path('neucom_20261120_incremental/timeout_validation')
    mc = Path('neucom_20261120_round3/matched_comparators')
    with ZipFile(d_path) as d, ZipFile(matched) as z:
        pins = json.loads(d.read('timeout_validation/portable_source_pins.json'))
        for name,digest in pins['members'].items():
            data = z.read(pins['prefix'] + name)
            if sha256(data).hexdigest() != digest:
                raise ValueError(name)
            save(name,data)
        save(mc/'formal/native_bank.json', z.read(
            'revision_neucom_20261120_round3/experiments/matched_comparators/formal/native_bank.json'))
        save(mc/'smoke/native_bank.json',(HERE/'inputs/native_bank.json').read_bytes())
        save(mc/'run.py',d.read('execution_source/matched_source/run.py'))
        save(dt/'engine.py',d.read('execution_source/engine.py'))
        save('pc3_v10_real_20260820/src/select_fixed_contrast_worlds.py',
             (HERE/'inputs/select_fixed_contrast_worlds.py').read_bytes())
    frozen_five.install(d_path,root/'checkpoints')
    print('Five-target runtime prepared in',root)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--assets',type=Path,default=CODE.parent.parent/'release_assets')
    cli.add_argument('--runtime',type=Path,default=CODE.parent/'outputs/five_runtime')
    args=cli.parse_args()
    prepare(args.assets,args.runtime.resolve())
