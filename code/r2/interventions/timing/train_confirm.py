"""Reuse the released 512-map trainer with the four confirmation seeds."""
import argparse
from pathlib import Path
import sys

CONFIRM = tuple(range(29001107,29001111))


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--bc-code',type=Path,required=True)
    args, argv = p.parse_known_args()
    sys.path.insert(0,str(args.bc_code.resolve(strict=True)))
    import train_bc
    train_bc.SEEDS = CONFIRM
    sys.argv[1:] = argv
    train_bc.main()


if __name__ == '__main__':
    main()
