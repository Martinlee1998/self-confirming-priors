"""Unactivated collector-only CPU validation, with one ephemeral identity pair."""
import importlib
import collector_async_runtime as base
import collector_validation_runtime as validation


def _cpu_supported(values, torch):
    if type(values) is not dict or set(values) != set(validation.KEYS[:-1]): return False
    dtypes = (torch.uint8, torch.float32, torch.float32, torch.int64, torch.float32,
              torch.float32, torch.float32, torch.bool, torch.float32, torch.float32)
    return not torch.is_grad_enabled() and not torch.is_inference_mode_enabled() and all(type(values[k]) is torch.Tensor
        and values[k].device.type == 'cpu' and values[k].layout == torch.strided
        and tuple(values[k].shape) == shape and values[k].dtype == dtype
        for k,shape,dtype in zip(validation.KEYS[:-1], validation.SHAPES[:-1], dtypes))


def _transport(original, state, counts):
    def move(values, device):
        import torch
        state['pair'] = None
        supported = state['enabled'] and type(device) is torch.device and device.type == 'cuda'
        supported = supported and _cpu_supported(values, torch)
        if supported:
            target = values['target_onehot5']; action = values['prev_action']
            # Nonbinary sum-one targets remain legal under the original model;
            # never validate their floating reduction on a different device.
            supported = bool(((target == 0) | (target == 1)).all().item())
        if supported:
            counts['CPU_input_checks'] += 1
            if bool(torch.any(target.sum(-1) != 1).item()):
                raise ValueError('exactly one A-E option must be selected')
            if action.min().item() < -1 or action.max().item() >= 17:
                raise ValueError('previous action out of range')
        moved = original(values, device)
        if supported:
            target = moved['target_onehot5']; action = moved['prev_action']
            state['pair'] = (target, target._version, action, action._version)
        return moved
    return move


def _cached_validate(state, counts):
    def check(target, action):
        pair = state['pair']
        if (pair is not None and target is pair[0] and action is pair[2]
                and target._version == pair[1] and action._version == pair[3]):
            counts['GPU_validation_skips'] += 1
            return
        counts['GPU_validation_fallback_calls'] += 1
        return validation._validate(target, action)
    return check


def build(module):
    collector, base_proof = base.build(module)
    policy = importlib.import_module('experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.model').TargetFreeRecurrentPolicy
    hooks = importlib.import_module('torch.nn.modules.module')
    compiled, identity = validation._compile(policy.forward)
    state = {'enabled': False, 'pair': None}
    counts = {'fast': 0, 'fallback': 0, 'CPU_input_checks': 0,
              'GPU_validation_skips': 0, 'GPU_validation_fallback_calls': 0}
    compiled.__globals__['_collector_validate'] = _cached_validate(state, counts)
    original_move = collector.__globals__['_move_to_device']
    collector.__globals__['_move_to_device'] = _transport(original_move, state, counts)
    def collect(**kwargs):
        kwargs = dict(kwargs)
        state['enabled'] = all(type(kwargs[k]) is policy and validation._plain_module(kwargs[k], hooks)
                               for k in ('model', 'reference'))
        for k in ('model', 'reference'):
            model = kwargs[k]
            kwargs[k] = (validation.Proxy(model, compiled, counts) if state['enabled']
                         else validation.Fallback(model, counts))
        try: return collector(**kwargs)
        finally:
            # Do not retain input CUDA tensors across the real PPO update.
            state['pair'] = None; state['enabled'] = False
    return collect, {'candidate_only': True, 'installed': False, 'base_proof': base_proof,
        'changes': ['collector_CPU_binary_input_validation_once_then_same_GPU_pair_version_skip'],
        'forward_source_bindings': {policy.forward.__qualname__: identity}, 'call_counts': counts,
        'forward_computation_body_unchanged': True, 'model_class_forward_and_update_unchanged': True,
        'pair_lifetime': 'latest_transfer_only_and_cleared_on_rollout_exit',
        'nonbinary_targets_and_unsupported_inputs_use_original_GPU_validation': True}
