"""Portable adaptation, NOT as-run source. Default preflight never runs a policy.

Use a self-contained extracted A/E tree (--tree), including both checkpoints,
with the exact fixed_actor.py beside this file. Execution compares software and
floating-point settings with the packaged --math-reference fit contract.
Historical KAT evidence does not promise bitwise equality across hardware.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

FITS = (41101001, 41101002)
WEIGHTS = dict(zip(FITS, (
    'dc838fcd782311d5111bc67a0d8efea4cf1a62a16a57ca61f851c132a1837ff4',
    'eb422f817f904cc76ea006272ab7bc39321193c5d2590955be1f650c83d2912b')))
ACTOR = '6ec954898ada235ae16ec9be33a3d0d4e9f971922da61e5a43914f8d46fe8525'
LOCKS = {'A': ('type_increment/lock.json', 'abb12416e30e548633527cdb1605987820ff926ad5f3d6863916d864ee00e50b'),
         'E': ('api_validation/evaluation_lock.json', 'bdac6003c7575574cf0fed958183cf14e74edcbacf604ef45dd00267a143e8cd')}
SOURCES = {
    'type_increment/engine.py': '10c194603647f2e660c2e6afd9c46ef5b124ba9af90632cd4f026908f53bfceb',
    'type_increment/run.py': '1f67f671e4f8fcb0af5e38453c0c3bb63749a04e4b2bb055641d69fb6d4dd479',
    'type_increment/shared_rollout.py': 'cf63ff64d89ec504a0df10d5ff9dfc264ab7c602283d76f215a33064990c2d7e',
    'type_increment/persistent.py': 'e6f1846616b384ee6213b7fe0569d35f45fb77faacaefe2ec9fc9beb75ef500a',
    'type_increment/prefetch_pool.py': 'e524f56e58d095cdfbbc40b7e64569b27dae69a6f2b4b17d68c29bda530c6e7b',
    'type_increment/reset_cache.py': 'a68b28b1a5cedd4440468519d5c720235c5bf44979a7e2e53021e2d372bf8c9f',
    'api_validation/run_evaluation.py': 'fc6dc20226a9e40242892af82084f4504db0b51b9d12723acd889b6511ddd9ed',
    'dependencies/round2/compute/eval_selector22.py': 'f7ba46eb4885c9ac0c95b4dc0b64db07fc3ddbec7275a32f43757ab2e326a05d',
    'dependencies/round2/compute/neural22.py': '91e84b8e3f1c942ca5224283bf49ab82e095619a3ab429ed43af2ece463c9006',
    'dependencies/round2/compute/audit_selector22.py': '1f1f0e6bea52a07f3b394f33d1a6c19a874b56e42a6cf9a56b40176652cd2e5f',
    'dependencies/round2/compute/selector22_formal/protocol.json': 'fd27e7ce106460e293c082c3759c5ff276bfcdaf9444f8bebe06ccc1f93e97de',
}
PINNED = 'dependencies/round2/pinned_project/experiments/alpagd_rl/formal_20260810/'
SOURCES.update({PINNED + name: value for name, value in {
    'oracle/frontier.py': '35ed20f9100b0b70bc9e18436f1d0f7660202c7cfb9d04f2690075d9b148cea8',
    'pc3_v11_graph_recovery/run_graph_recovery.py': 'aa6b0add4ba9559ee0e240fdc102c42fe863d34d82ea47cac2b2fcbde3d11848',
    'pc3_v13_evidence_seeking/protocol.json': '9f228bd775c3a8bc7782d620c7963c257b7afd9e19d3fc1e1b6db672bed89879',
    'pc3_v13_evidence_seeking/run_evidence_seeking.py': '2a8a68aa0550fb1a9f6c043f07a4ef7c85136ffdbb9fb16849981c6704cc84e4',
    'pc3_v9_observation_consistent/model.py': 'd1de612f7186186c3df6a755332d3d477dfdd5c5512ffe3fad7a557a6da0afd5',
    'pc3_v9_observation_consistent/observable.py': 'c3f4910c023d3bff95e18f2a24c74b4a6b2c03a5ea34f6dc0ba3bfe70fbeacd9',
    'training/memory.py': 'c54697c660754fccdc7d687260029bed4ecc57150bbb466066b77cee3e79fcda',
    'training/models.py': 'bd5b58104e350e96b319c62d80b197367d4382e34582753be1963fc00fe62902',
}.items()})


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            value.update(chunk)
    return value.hexdigest()


def checked(root, name, expected):
    path = (root / name).resolve(strict=True)
    require(path.is_relative_to(root), 'Dependency escapes tree')
    require(sha(path) == expected, 'Identity mismatch: ' + name)
    return path


def preflight(tree, actor):
    bindings = {}
    for name, expected in SOURCES.items():
        checked(tree, name, expected)
        bindings[name] = expected
    require(sha(actor) == ACTOR, 'FixedWidthActor identity mismatch')
    bindings['fixed_actor.py'] = ACTOR
    protocol = read(tree / 'dependencies/round2/compute/selector22_formal/protocol.json')
    for fit, expected in WEIGHTS.items():
        name = f'dependencies/round2/compute/controller_{fit}/checkpoint.pt'
        checked(tree, name, expected)
        require(protocol['fit_checkpoint_hashes'][str(fit)] == expected, 'Checkpoint protocol mismatch')
        bindings[name] = expected
    locked = {}
    for wave, (name, expected) in LOCKS.items():
        locked[wave] = read(checked(tree, name, expected))
        bindings[name] = expected
        lock = locked[wave]
        require(tuple(lock['fits']) == FITS, 'Fit grid mismatch')
        folder = tree / ('type_increment' if wave == 'A' else 'api_validation')
        contract_path = folder / 'formal/contract.json'
        contract_expected = {
            'A': '776acb708e04c4a4c9229de366de53e28987a6f5fbe4f270f424cc1017afbc7d',
            'E': '65bf7d31a3fbe6e30650104f8783a1855d63ea5e83fac1628964355730cfd86c'}[wave]
        checked(tree, contract_path.relative_to(tree).as_posix(), contract_expected)
        bindings[contract_path.relative_to(tree).as_posix()] = contract_expected
        contract = read(contract_path)
        require(contract['lock_sha256'] == expected, 'Historical contract lock mismatch')
        hashes = contract['fixed_proposals_sha256' if wave == 'A' else 'proposal_sha256']
        slots = lock['fixed_proposal_slots']
        require(set(hashes) == set(slots), 'Prior slot coverage mismatch')
        require({p.stem for p in (folder / 'parsed').glob('*.json')} == set(slots), 'Parsed membership mismatch')
        cohort = read(folder / 'analysis.json')
        eligible = [row for row in cohort['slots'] if row['eligible']]
        require(cohort['complete'] and [row['id'] for row in eligible] == slots, 'Cohort membership mismatch')
        for row in eligible:
            path = folder / 'parsed' / (row['id'] + '.json')
            checked(tree, path.relative_to(tree).as_posix(), hashes[row['id']])
            require(read(path) == row['parsed_prior'], 'Cohort prior mismatch')
            bindings[path.relative_to(tree).as_posix()] = hashes[row['id']]
    return locked, bindings


def bind_pipeline(tree, wave, lock):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(tree / 'type_increment'))
    import engine
    import run as pipeline
    from persistent import EffectiveGraph
    require(engine.R2.resolve() == tree / 'dependencies/round2/compute', 'R2 relocation mismatch')
    require(engine.COHORT.resolve() == tree / 'type_increment', 'A prior relocation mismatch')
    require(not engine.torch.cuda.is_initialized(), 'CUDA initialized before pool')
    if wave == 'E':
        sys.path.insert(0, str(tree / 'api_validation'))
        import run_evaluation
        pipeline.proposal = run_evaluation.proposal
        pipeline.SLOTS = tuple(lock['fixed_proposal_slots'])
    require(pipeline.SLOTS == tuple(lock['fixed_proposal_slots']), 'Pipeline slot mismatch')
    e = engine.e
    require((e.HORIZON, e.WINDOW, e.DECISIONS) == tuple(lock['caps'][k] for k in
            ('native_steps', 'target_window', 'decisions')), 'Native caps mismatch')
    pipeline.proposal_data = {s: pipeline.proposal(s) for s in pipeline.SLOTS}
    for _, projected, soft in pipeline.proposal_data.values():
        numeric = e.new_graph(projected)
        effective = EffectiveGraph(numeric, soft)
        require(all(numeric.probability(i, j) == effective.probability(i, j)
                    for i in range(e.NODES) for j in range(e.NODES)), 'Initial graph gate mismatch')
    return pipeline, engine


def runtime_identity(torch):
    return dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                matmul_precision=torch.get_float32_matmul_precision(),
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tree', type=Path, required=True)
    p.add_argument('--wave', choices=tuple(LOCKS), required=True)
    p.add_argument('--fit', type=int, choices=FITS, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--execute', action='store_true')
    p.add_argument('--check-imports', action='store_true')
    p.add_argument('--math-reference', type=Path)
    args = p.parse_args()
    require(not sys.flags.optimize, 'Assertions must remain enabled')
    tree, out = args.tree.resolve(strict=True), args.out.resolve()
    require(not out.exists() and not out.is_relative_to(tree) and not tree.is_relative_to(out),
            'Output must be fresh, outside the extracted evidence tree')
    require(1 <= args.workers <= 9, 'Workers outside original supported range')
    require(not any(k in os.environ for k in ('NATIVE22_R2', 'NATIVE22_COHORT')), 'External dependency overrides prohibited')
    actor = Path(__file__).resolve().with_name('fixed_actor.py')
    locks, bindings = preflight(tree, actor)
    lock = locks[args.wave]
    if args.preflight:
        if args.check_imports:
            bind_pipeline(tree, args.wave, lock)
        print(json.dumps(dict(preflight=True, imports_checked=args.check_imports,
                              fixed_cuda_width=32, policy_executions=0, environment_resets=0,
                              source_bindings=bindings, planned_wave_counts=lock['physical_episodes'])))
        return
    require(args.math_reference is not None, 'Packaged fit contract --math-reference required')
    reference_path = args.math_reference.resolve(strict=True)
    require(reference_path == tree / f'numerical_control/formal_{args.wave}/{args.fit}/contract.json',
            'Math reference must be this wave/fit packaged control contract')
    reference = read(reference_path)
    require(reference['wave'] == args.wave and reference['fit'] == args.fit
            and reference['fixed_cuda_width'] == 32
            and reference['checkpoints_sha256'][str(args.fit)] == WEIGHTS[args.fit],
            'Math reference wave/fit/width/checkpoint mismatch')
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        require(os.environ.get(key) == '1', 'Require externally configured single-thread math: ' + key)
    pipeline, engine = bind_pipeline(tree, args.wave, lock)
    from prefetch_pool import CachedPool
    from fixed_actor import FixedWidthActor, bind_pool
    torch = engine.torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pool = CachedPool(args.workers, lock['batched_max_worlds'], max_reset_states=192)
    try:
        bind_pool(pool)
        runtime = runtime_identity(torch)
        expected_math = {key: reference['math_' + key] for key in runtime}
        require(runtime == expected_math, 'Actual software/floating-point settings differ from packaged math reference')
        torch.cuda.set_per_process_memory_fraction(.24)
        model, checkpoint = engine.model(args.fit)
        require(checkpoint == WEIGHTS[args.fit], 'Loaded checkpoint mismatch')
        model = FixedWidthActor(model, 32)
        bound_run = pool.run

        def run_with_kernel_receipt(*positional, **keywords):
            rows, cost = bound_run(*positional, **keywords)
            return rows, dict(cost, fixed_cuda_width=32,
                              numerical_control='portable-adaptation-not-as-run')

        pool.run = run_with_kernel_receipt
        out.mkdir(parents=True, exist_ok=False)
        engine.receipt(out / 'portable_contract.json', dict(
            representation='portable-adaptation-not-as-run', wave=args.wave, fit=args.fit,
            fixed_cuda_width=32, source_bindings=bindings, runtime=runtime,
            math_reference_sha256=sha(reference_path), cross_hardware_bitwise_equality_claimed=False,
            provider_calls=0, training_updates=0, independent_replication=False))
        engine.receipt(out / 'checkpoint.json', {'sha256': checkpoint})
        reset_hashes = {}
        result = pipeline.formal(out, args.fit, model, pool, lock, reset_hashes)
        require(len(reset_hashes) == len(lock['streams']) * (64 + 128), 'Reset identity coverage mismatch')
        engine.receipt(out / 'portable_identity_complete.json', dict(
            result, matched_world_keys=len(reset_hashes), wave=args.wave, fit=args.fit, fixed_cuda_width=32))
    finally:
        pool.close()


if __name__ == '__main__':
    main()
