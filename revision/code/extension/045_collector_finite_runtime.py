"""Experimental finite-barrier candidate; builds on the tested collector only."""
import collector_execution_runtime as base


def _fused_finite(original):
    def finite(*values):
        # Retain original arity/type/device and short-circuit semantics outside
        # the five ordinary dense CUDA floating tensors used by collection.
        if len(values) != 5:
            return original(*values)
        import torch
        if not all(type(value) is torch.Tensor for value in values):
            return original(*values)
        device = values[0].device
        if device.type != 'cuda' or not all(
            value.device == device and value.layout == torch.strided
            and value.is_floating_point() for value in values
        ):
            return original(*values)
        checks = [torch.isfinite(value).all() for value in values]
        return bool(torch.stack(checks).all().item())
    return finite


def build(module):
    collector, base_proof = base.build(module)
    # base.build owns a fresh globals dictionary. Never patch module globals.
    original = collector.__globals__['_finite']
    assert original is module._finite
    collector.__globals__['_finite'] = _fused_finite(original)
    return collector, {
        'candidate_only': True, 'installed': False, 'base_proof': base_proof,
        'changes': ['five_dense_same_device_CUDA_float_finite_checks_one_host_read'],
        'fallback': 'original_for_other_arities_types_layouts_dtypes_devices',
        'finite_rejection_still_before_sampling_and_backend_step': True,
        'original_module_unchanged': module._finite is original,
    }
