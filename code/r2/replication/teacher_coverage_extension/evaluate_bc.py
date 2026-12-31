"""Run the full matched five-target panel with one new BC4000 controller."""
import argparse
import io
import json
import os
from pathlib import Path
import sys

from train_bc import INPUTS, ROLE, SEEDS, TARGETS, UPDATES, parameters, sha


def load_actor(models, actor):
    import torch
    from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.model import TargetFreeRecurrentPolicy

    folder = models / f'{actor}_strong'
    meta = json.loads((folder / 'complete.json').read_bytes())
    assert (meta['seed'], meta['role'], meta['updates'], meta['parent']) == (actor, 'strong', UPDATES, None)
    assert meta['public_inputs_sha256'] == INPUTS and meta['label_positions'] == UPDATES * 256
    path = folder / 'behavior_weights.pt'
    blob = path.read_bytes()
    if sha(blob) != meta['behavior_sha256']:
        raise ValueError(f'Incorrect exported weights for seed {actor}')
    state = torch.load(io.BytesIO(blob), map_location='cpu', weights_only=True)
    assert state['format'] == 'MEND-five-target-behavior-weights-v1'
    assert (state['actor'], state['role'], state['target_order']) == (actor, ROLE, TARGETS)
    model = TargetFreeRecurrentPolicy()
    model.load_state_dict(state['state_dict'], strict=True)
    if parameters(model) != meta['final_model_sha256']:
        raise ValueError('Export differs from the trained policy')
    info = dict(actor=actor, role=ROLE, sha256=meta['behavior_sha256'],
                path=str(path.relative_to(models)))
    return model.requires_grad_(False).to('cuda').eval(), info


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--runtime', type=Path, required=True)
    cli.add_argument('--five', type=Path, required=True, help='Directory containing the R2 five.py')
    cli.add_argument('--models', type=Path, required=True)
    cli.add_argument('--seed', type=int, required=True, choices=SEEDS)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    if not __debug__:
        cli.error('Run without -O')
    os.environ['MEND_EXPERIMENT_ROOT'] = str(args.runtime.resolve(strict=True))
    sys.path.insert(0, str(args.five.resolve(strict=True)))
    import five

    assert args.seed not in five.m.CONTROLLERS and five.WIDTH == 32
    assert five.DEPTH == ('N', 'ES', 'G', 'Delay2', 'Delay3')
    five.d.ACTORS = SEEDS
    five.d.load_actor = lambda actor: load_actor(args.models, actor)
    sys.argv = [five.__file__, '--suite', 'full', '--actor', str(args.seed),
                '--workers', '4', '--eval-width', '2', '--out', str(args.out)]
    if args.smoke:
        sys.argv.append('--smoke')
    five.main()


if __name__ == '__main__':
    main()
