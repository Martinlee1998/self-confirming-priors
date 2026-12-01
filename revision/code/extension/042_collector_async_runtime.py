"""Unactivated combined collector candidate: finite fusion and H2D enqueueing."""
import collector_finite_runtime as finite


def _async_inputs(original):
    def move(values, device):
        if type(values) is not dict or len(values) != 10:
            return original(values, device)
        import torch
        if type(device) is not torch.device or device.type != 'cuda' or not all(
            type(value) is torch.Tensor and value.device.type == 'cpu'
            and value.layout == torch.strided for value in values.values()
        ):
            return original(values, device)
        # Same current stream, same values/dtypes/order; no pinning or D2H.
        # Collector retains inputs unmodified through its finite/action barrier.
        return {name: value.to(device, non_blocking=True) for name, value in values.items()}
    return move


def build(module):
    collector, finite_proof = finite.build(module)
    original = collector.__globals__['_move_to_device']
    assert original is module._move_to_device
    collector.__globals__['_move_to_device'] = _async_inputs(original)
    return collector, {
        'candidate_only': True, 'installed': False, 'finite_proof': finite_proof,
        'changes': ['enqueue_exact10_dense_CPU_inputs_to_same_CUDA_device_nonblocking'],
        'fallback': 'original_for_other_mappings_arity_types_layouts_devices',
        'streams_pinning_D2H_unchanged': True,
        'original_module_unchanged': module._move_to_device is original,
    }
