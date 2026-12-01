"""Single actor-only revision of the isolated GRU candidate; not installed.

The reference model remains its original eager object. Capture code, pool
strategy, precision and operators are inherited unchanged from the first
candidate. The per-process capture-residency limit is defined by the executable byte-budget argument.
"""
import inspect
import textwrap

import gru_graph_runtime as base


# Retain the same five CPU source/proxy tests for this entrypoint.
_tree, _LOOP, _Proxy = base._tree, base._LOOP, base._Proxy


class _State(base._State):
    def run_core(self, role, fused, hidden, episode_boundary):
        if role == 'reference':
            if self.closed:
                raise RuntimeError('GRU graph state is closed')
            self.proof['eager_reference_core_test_calls'] += 1
            return self._eager(role, fused, hidden, episode_boundary)
        return super().run_core(role, fused, hidden, episode_boundary)


def build(model, reference, *, pool_limit_bytes=768 * 1024 ** 2):
    """Return actor proxy, ORIGINAL reference, mutable proof and closeable state."""
    import torch
    assert int(pool_limit_bytes) == 768 * 1024 ** 2, 'Fixed revised actor-only budget'
    assert model is not reference and model.gru is not reference.gru
    proof = {'candidate_only': True, 'installed': False, 'actor_only': True,
             'reference_path': 'original_model_eager',
             'supported_shape': [256, 2, 256], 'pool_limit_bytes': int(pool_limit_bytes),
             'graph_calls': {'actor': 0, 'reference': 0},
             'fallback_calls': {'actor': 0, 'reference': 0}, 'captures': {},
             'eager_reference_core_test_calls': 0,
             'resident_capture_bytes_conservative_sum': 0, 'closed': False,
             'capture_requires_existing_update_lock': True,
             'original_model_class_parameters_state_dict_and_optimizer_unchanged': True}
    state = _State(model, reference, torch, pool_limit_bytes, proof)
    forward = type(model).forward
    tree, anchors = _tree(textwrap.dedent(inspect.getsource(forward)))
    namespace = dict(forward.__globals__)
    assert '_gru_graph_core_dispatch' not in namespace
    namespace['_gru_graph_core_dispatch'] = base._dispatch
    exec(compile(tree, '<update-only-actor-gru-graph>', 'exec'), namespace)
    proof['AST_anchors'] = {'actor': anchors}
    return _Proxy(model, 'actor', state, namespace['forward']), reference, proof, state
