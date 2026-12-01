"""Portable scientific rerun binding; not the exact approved as-run executor.

This module never starts a run on import. Original model, graph, selector and
Full22 implementation files are packaged separately with source provenance.
"""
import argparse
import json
import os
from pathlib import Path
import sys


def bindings(root):
    root = root.resolve()
    cap = root / 'experiments/capacity'
    runtime = root / 'runtime'
    os.environ['NATIVE22_R2'] = str(runtime / 'compute')
    os.environ['NATIVE22_PRO2'] = str(runtime / 'priors/pro_2.json')
    os.environ['NATIVE22_SCRIPT_ENGINE'] = str(runtime / 'full22/run.py')
    sys.path[:0] = [str(cap), str(runtime / 'compute'), str(root / 'numerical_control')]
    import graph_panel as graph
    import eval_selector22 as e
    import numpy as np
    import torch
    from collections import OrderedDict
    from copy import deepcopy
    from fixed_actor import FixedWidthActor
    # Reuse the approved probability-only compact binding without importing its
    # machine-specific Runtime constructor or scheduler/resource controls.
    from portable_bindings import bind_compact
    original = e.StableEnv
    ns = dict(OrderedDict=OrderedDict, deepcopy=deepcopy, np=np, ORIGINAL=original)
    e.bind_source(cap / 'implementation/reset_cache.py', {'Clone', 'ResetCache'}, ns)
    cache = ns['ResetCache'](192)
    compact, handoff = bind_compact(cap / 'implementation/active_batch_v2.py',
                                   dict(torch=torch, np=np, time=__import__('time')))
    return graph, e, cache, compact, FixedWidthActor, handoff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--actor', required=True)
    parser.add_argument('--prior', choices=('mean', 'pro2'), required=True)
    parser.add_argument('--stream', type=int, choices=range(4))
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--math-reference',type=Path,
                        help='Public KAT JSON retaining approved math_neural software/FP fields')
    args = parser.parse_args()
    # Registration is pure Python: importing it performs no policy inference.
    sys.path.insert(0, str(args.root.resolve() / 'numerical_control'))
    from portable_bindings import manifest
    candidates = [j for j in manifest()['jobs'] if j['actor'] == args.actor
                  and j['prior'] == args.prior and j['stream'] == args.stream]
    if len(candidates) != 1:
        parser.error('Choose one registered whole job; script requires --stream')
    if args.output.exists():
        parser.error('Output must be a fresh directory')
    graph, e, cache, compact, fixed, _ = bindings(args.root)
    import torch
    import numpy as np
    math = dict(torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version() if args.actor!='script' else None,
                default_dtype=str(torch.get_default_dtype()),
                float32_matmul_precision=torch.get_float32_matmul_precision(),
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                tf32_cudnn=torch.backends.cudnn.allow_tf32,
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                default_device=str(torch.get_default_device()))
    if args.actor != 'script':
        math.update(cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                    cudnn_tf32_override=os.environ.get('NVIDIA_TF32_OVERRIDE'))
        if args.math_reference is None:
            parser.error('Neural rerun requires --math-reference from public approved KAT')
        reference=json.loads(args.math_reference.read_text())
        reference=reference.get('math_neural',reference)
        if any(key not in reference or reference[key]!=value for key,value in math.items()):
            parser.error('Current software/FP settings differ from the approved math reference; no flags changed')
        e.StableEnv = cache
        def run_batch(model, specs, soft, device='cuda'):
            if device != 'cuda':
                raise ValueError('Approved fixed-width backend requires CUDA')
            return compact(fixed(model, 32), [e.Episode(s, soft) for s in specs],
                           e, device=device)[0]
        e.run_batch = run_batch
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/'portable_binding.json').open('x',encoding='utf8') as f:
        json.dump(dict(exact_as_run_executor=False,fixed_neural_width=32,
                       portable_cross_hardware_bitwise_identity_claimed=False,
                       math=math,actor=args.actor,prior=args.prior,stream=args.stream),f,indent=2)
        f.write('\n')
    graph.HERE = args.output.resolve()
    job = candidates[0]
    graph.run(argparse.Namespace(actor=job['actor'], prior=job['prior'],
              stage=job['stage'], stream=job['stream'], smoke=args.smoke,
              attempt=1, batch=32))


if __name__ == '__main__':
    main()
