"""Unactivated update-only GRU graph candidate; original modules are never patched.

build() and every proxy/core call belong inside the caller's existing full-update
lock. This module neither acquires nor bypasses that production lock.
"""
import ast
import copy
import gc
import inspect
import textwrap


_LOOP = """states, before = [], []
for index in range(time):
    keep = (~episode_boundary[index].bool()).float().unsqueeze(-1)
    state = state * keep
    before.append(state)
    state = self.gru(fused[index], state)
    states.append(state)
recurrent = torch.stack(states)
"""


def _tree(source):
    tree = ast.parse(textwrap.dedent(source))
    assert len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef)
    function = tree.body[0]
    assert function.name == 'forward' and not function.decorator_list
    expected = [ast.dump(n, include_attributes=False) for n in ast.parse(_LOOP).body]
    matches = [i for i in range(len(function.body) - 2)
               if [ast.dump(n, include_attributes=False) for n in function.body[i:i + 3]] == expected]
    assert len(matches) == 1, 'Original three-statement GRU loop must occur exactly once'
    at = matches[0]
    function.body[at:at + 3] = ast.parse(
        'recurrent, _graphed_before, state = _gru_graph_core_dispatch(self, fused, state, episode_boundary)'
    ).body
    replacements = 0
    class Before(ast.NodeTransformer):
        def visit_Call(self, node):
            nonlocal replacements
            if ast.unparse(node) == 'torch.stack(before)':
                replacements += 1
                return ast.copy_location(ast.Name(id='_graphed_before', ctx=ast.Load()), node)
            return self.generic_visit(node)
    Before().visit(tree)
    assert replacements == 1, 'Original before-state output must occur exactly once'
    ast.fix_missing_locations(tree)
    return tree, {'loop_blocks': len(matches), 'before_outputs': replacements}


def _dispatch(proxy, fused, hidden, boundary):
    return proxy._graph_state.run_core(proxy._graph_role, fused, hidden, boundary)


class _Proxy:
    def __init__(self, model, role, state, forward):
        self._model, self._graph_role, self._graph_state = model, role, state
        self._copied_forward = forward

    def __getattr__(self, name):
        return getattr(self._model, name)

    def __call__(self, *args, **kwargs):
        torch = self._graph_state.torch
        pixels = kwargs.get('pixels', args[0] if args else None)
        supported = (pixels is not None and getattr(pixels, 'ndim', None) == 5
                     and tuple(pixels.shape[:2]) == (256, 2)
                     and pixels.device.type == 'cuda'
                     and torch.is_grad_enabled() == (self._graph_role == 'actor')
                     and not self._graph_state.closed)
        if not supported:
            self._graph_state.proof['fallback_calls'][self._graph_role] += 1
            return self._model(*args, **kwargs)
        return self._copied_forward(self, *args, **kwargs)


class _State:
    def __init__(self, model, reference, torch, limit, proof):
        self.models = {'actor': model, 'reference': reference}
        self.torch, self.limit, self.proof = torch, int(limit), proof
        self.cores, self.captures = {}, {}
        self.closed = False

    def _core(self, role):
        if role not in self.cores:
            torch = self.torch
            class Core(torch.nn.Module):
                def __init__(self, gru):
                    super().__init__()
                    self.gru = gru
                def forward(self, fused, hidden, boundary):
                    state = hidden
                    states, before = [], []
                    for index in range(fused.shape[0]):
                        keep = (~boundary[index].bool()).float().unsqueeze(-1)
                        state = state * keep
                        before.append(state)
                        state = self.gru(fused[index], state)
                        states.append(state)
                    return self._outputs(states, before, state)
                @staticmethod
                def _outputs(states, before, state):
                    return torch.stack(states), torch.stack(before), state
            core = Core(self.models[role].gru)
            assert tuple(core.parameters()) == tuple(self.models[role].gru.parameters())
            self.cores[role] = core
        return self.cores[role]

    def _supported(self, role, fused, hidden, boundary):
        torch = self.torch
        return (not self.closed and fused.device.type == 'cuda'
                and fused.device == hidden.device == boundary.device
                and tuple(fused.shape) == (256, 2, 256)
                and tuple(hidden.shape) == (2, 256)
                and tuple(boundary.shape) == (256, 2)
                and fused.dtype == hidden.dtype == torch.float32
                and boundary.dtype == torch.bool and not hidden.requires_grad
                and torch.is_grad_enabled() == (role == 'actor')
                and fused.requires_grad == (role == 'actor')
                and not torch.is_autocast_enabled()
                and self.models[role].gru.input_size == 256
                and self.models[role].gru.hidden_size == 256)

    def _capture(self, role, fused, hidden, boundary):
        torch = self.torch
        core = self._core(role)
        parameters = tuple(core.parameters())
        assert len(parameters) == 4
        if role == 'actor':
            assert all(p.requires_grad for p in parameters)
        torch.cuda.synchronize(fused.device)
        torch.cuda.empty_cache()
        before_allocated = torch.cuda.memory_allocated(fused.device)
        before_reserved = torch.cuda.memory_reserved(fused.device)
        # Detached samples are essential: retaining real fused would retain the
        # upstream image encoder's entire autograd graph between microsteps.
        samples = (fused.detach().clone().requires_grad_(role == 'actor'),
                   hidden.detach().clone(), boundary.detach().clone())
        if role == 'actor':
            callable_ = torch.cuda.make_graphed_callables(core, samples)
            capture = {'callable': callable_, 'samples': samples}
        else:
            stream = torch.cuda.Stream(device=fused.device)
            stream.wait_stream(torch.cuda.current_stream(fused.device))
            with torch.cuda.stream(stream), torch.no_grad():
                for _ in range(3):
                    outputs = core(*samples)
                del outputs
            torch.cuda.current_stream(fused.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(graph, stream=stream):
                outputs = core(*samples)
            capture = {'graph': graph, 'samples': samples, 'outputs': outputs, 'stream': stream}
        self.captures[role] = capture
        torch.cuda.synchronize(fused.device)
        torch.cuda.empty_cache()
        allocated_delta = max(0, torch.cuda.memory_allocated(fused.device) - before_allocated)
        reserved_delta = max(0, torch.cuda.memory_reserved(fused.device) - before_reserved)
        self.proof['captures'][role] = {
            'allocated_delta_bytes': allocated_delta, 'reserved_delta_bytes': reserved_delta,
            'sample_shapes': [list(x.shape) for x in samples],
            'parameter_objects_unchanged': all(a is b for a, b in zip(parameters, self.models[role].gru.parameters())),
            'upstream_encoder_graph_retained': False,
        }
        total = sum(max(v['allocated_delta_bytes'], v['reserved_delta_bytes'])
                    for v in self.proof['captures'].values())
        self.proof['resident_capture_bytes_conservative_sum'] = total
        if total > self.limit:
            self.close()
            raise RuntimeError(f'GRU capture residency {total} exceeds per-process limit {self.limit}')

    def run_core(self, role, fused, hidden, episode_boundary):
        if role not in self.models:
            raise ValueError(role)
        if self.closed:
            raise RuntimeError('GRU graph state is closed')
        if not self._supported(role, fused, hidden, episode_boundary):
            self.proof['fallback_calls'][role] += 1
            # Use the original core, not a previously graphed Module.forward.
            return self._eager(role, fused, hidden, episode_boundary)
        if role not in self.captures:
            self._capture(role, fused, hidden, episode_boundary)
        self.proof['graph_calls'][role] += 1
        capture = self.captures[role]
        if role == 'actor':
            return capture['callable'](fused, hidden, episode_boundary)
        for target, source in zip(capture['samples'], (fused, hidden, episode_boundary)):
            target.copy_(source)
        capture['graph'].replay()
        return capture['outputs']

    def _eager(self, role, fused, hidden, boundary):
        torch = self.torch
        state, states, before = hidden, [], []
        for index in range(fused.shape[0]):
            keep = (~boundary[index].bool()).float().unsqueeze(-1)
            state = state * keep
            before.append(state)
            state = self.models[role].gru(fused[index], state)
            states.append(state)
        return torch.stack(states), torch.stack(before), state

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.captures.clear()
        self.cores.clear()
        gc.collect()
        if self.torch.cuda.is_initialized():
            self.torch.cuda.synchronize()
            self.torch.cuda.empty_cache()
        self.proof['closed'] = True


def build(model, reference, *, pool_limit_bytes=256 * 1024 ** 2):
    """Return two non-installed proxies, mutable proof and releasable core state."""
    import torch
    assert int(pool_limit_bytes) == 256 * 1024 ** 2, 'Fixed per-process pool budget'
    assert model is not reference and model.gru is not reference.gru
    proof = {'candidate_only': True, 'installed': False,
             'supported_shape': [256, 2, 256], 'pool_limit_bytes': int(pool_limit_bytes),
             'graph_calls': {'actor': 0, 'reference': 0},
             'fallback_calls': {'actor': 0, 'reference': 0}, 'captures': {},
             'resident_capture_bytes_conservative_sum': 0, 'closed': False,
             'capture_requires_existing_update_lock': True,
             'original_model_class_parameters_state_dict_and_optimizer_unchanged': True}
    state = _State(model, reference, torch, pool_limit_bytes, proof)
    proxies = []
    for role, original in (('actor', model), ('reference', reference)):
        forward = type(original).forward
        source = textwrap.dedent(inspect.getsource(forward))
        tree, anchors = _tree(source)
        namespace = dict(forward.__globals__)
        assert '_gru_graph_core_dispatch' not in namespace
        namespace['_gru_graph_core_dispatch'] = _dispatch
        exec(compile(tree, '<update-only-gru-graph>', 'exec'), namespace)
        proxies.append(_Proxy(original, role, state, namespace['forward']))
        proof.setdefault('AST_anchors', {})[role] = anchors
    return proxies[0], proxies[1], proof, state
