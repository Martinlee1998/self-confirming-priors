"""Replicate native imitation fits using the existing fixed training corpus."""
from pathlib import Path
import argparse
import sys

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('compute', type=Path, help='AE directory containing neural22.py')
    p.add_argument('destination', type=Path)
    p.add_argument('seed', type=int, choices=range(41101003, 41101011))
    p.add_argument('--corpus', type=Path, help='Native demonstrations (default: compute/corpus)')
    args = p.parse_args()
    if not __debug__:
        p.error('Run without -O')
    source = args.compute.resolve(strict=True)
    data = (args.corpus or source / 'corpus').resolve(strict=True)
    if not (data / 'summary.json').is_file() or len(list(data.glob('*.npz'))) != 511:
        p.error('Expected summary.json and 511 nonempty native demonstrations')
    out = args.destination.resolve()
    out.mkdir(exist_ok=True, parents=True)
    corpus = out / 'corpus'
    try:
        corpus.symlink_to(data, target_is_directory=True)
    except FileExistsError:
        if not corpus.samefile(data):
            raise ValueError(f'Destination already uses a different corpus: {corpus}')
    if (out / f'controller_{args.seed}').exists():
        raise FileExistsError(f'Not replacing a prior run for {args.seed}')
    sys.path.insert(0, str(source))
    import neural22
    assert Path(neural22.__file__).resolve() == source / 'neural22.py'
    neural22.HERE = out
    neural22.train(args.seed)

if __name__ == '__main__':
    main()
