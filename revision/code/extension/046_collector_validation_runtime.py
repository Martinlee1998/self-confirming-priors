"""Candidate only: collector-local checked-forward proxies; no model mutation."""
import ast
import hashlib
import inspect
import importlib
import textwrap
import collector_async_runtime as base

TARGET = "if torch.any(target_onehot5.sum(-1) != 1):\n raise ValueError('exactly one A-E option must be selected')"
ACTION = "if prev_action.numel() and (prev_action.min().item() < -1 or prev_action.max().item() >= ACTION_COUNT):\n raise ValueError('previous action out of range')"
KEYS = ('pixels', 'hud16', 'achieved22', 'prev_action', 'prev_observable_achievement_delta',
        'ego_delta', 'facing', 'episode_boundary', 'target_onehot5', 'normalized_target_age', 'hidden')
SHAPES = ((1,16,64,64,3), (1,16,16), (1,16,22), (1,16), (1,16,22),
          (1,16,2), (1,16,2), (1,16), (1,16,5), (1,16), (16,256))


def _validate(target, action):
    import torch
    # One host transfer, original target-before-action exception priority.
    flags = torch.stack((torch.any(target.sum(-1) != 1), action.min() < -1,
                         action.max() >= 17)).cpu().tolist()
    if flags[0]: raise ValueError('exactly one A-E option must be selected')
    if flags[1] or flags[2]: raise ValueError('previous action out of range')


def _compile(forward):
    source = textwrap.dedent(inspect.getsource(forward)); tree = ast.parse(source)
    assert len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef)
    fn = tree.body[0]; assert fn.name == 'forward' and forward.__globals__['ACTION_COUNT'] == 17
    anchors = [ast.dump(ast.parse(x).body[0], include_attributes=False) for x in (TARGET, ACTION)]
    indexes = [[i for i,n in enumerate(fn.body) if ast.dump(n, include_attributes=False)==x] for x in anchors]
    assert len(indexes[0]) == len(indexes[1]) == 1 and indexes[1][0] == indexes[0][0]+1
    i = indexes[0][0]
    fn.body[i:i+2] = ast.parse('_collector_validate(target_onehot5, prev_action)').body
    fn.name = '_collector_checked_forward'; ast.fix_missing_locations(tree)
    namespace = dict(forward.__globals__); namespace['_collector_validate'] = _validate
    exec(compile(tree, '<collector-validation-only>', 'exec'), namespace)
    return namespace[fn.name], hashlib.sha256(source.encode()).hexdigest()


def _supported(kwargs):
    import torch
    if torch.is_grad_enabled() or set(kwargs) != set(KEYS): return False
    values = [kwargs[k] for k in KEYS]
    if not all(type(v) is torch.Tensor for v in values): return False
    device = values[0].device
    dtypes = (torch.uint8, torch.float32, torch.float32, torch.int64, torch.float32,
              torch.float32, torch.float32, torch.bool, torch.float32, torch.float32, torch.float32)
    return device.type == 'cuda' and all(v.device == device and v.layout == torch.strided
        and tuple(v.shape) == shape and v.dtype == dtype
        for v,shape,dtype in zip(values, SHAPES, dtypes))


class Proxy:
    def __init__(self, model, compiled, counts=None):
        self.model = model; self.compiled = compiled
        self.counts = counts if counts is not None else {'fast': 0, 'fallback': 0}
    def eval(self): self.model.eval(); return self
    def __call__(self, *args, **kwargs):
        if args or not _supported(kwargs):
            self.counts['fallback'] += 1
            return self.model(*args, **kwargs)
        self.counts['fast'] += 1
        return self.compiled(self.model, **kwargs)


def _plain_module(model, module_hooks):
    return ('forward' not in vars(model)
        and not getattr(model, '_forward_pre_hooks', {})
        and not getattr(model, '_forward_hooks', {})
        and not getattr(module_hooks, '_global_forward_pre_hooks', {})
        and not getattr(module_hooks, '_global_forward_hooks', {}))


def build(module):
    collector, base_proof = base.build(module)
    policy = importlib.import_module('experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.model').TargetFreeRecurrentPolicy
    module_hooks = importlib.import_module('torch.nn.modules.module')
    compiled, identity = _compile(policy.forward)
    counts = {'fast': 0, 'fallback': 0}
    def wrap(model):
        safe = type(model) is policy and _plain_module(model, module_hooks)
        if safe: return Proxy(model, compiled, counts)
        # Count calls while retaining original Module.__call__/instance behavior.
        return Fallback(model, counts)
    def collect(**kwargs):
        kwargs = dict(kwargs)
        kwargs['model'] = wrap(kwargs['model']); kwargs['reference'] = wrap(kwargs['reference'])
        return collector(**kwargs)
    return collect, {'candidate_only': True, 'installed': False, 'base_proof': base_proof,
        'changes': ['collector_only_forward_validation_three_host_reads_to_one_per_model'],
        'forward_source_bindings': {policy.forward.__qualname__: identity},
        'call_counts': counts,
        'forward_validation_AST_anchor_counts': {'target_check': 1, 'action_check': 1},
        'forward_computation_body_unchanged': True,
        'model_class_forward_and_update_unchanged': True}


class Fallback:
    def __init__(self, model, counts): self.model = model; self.counts = counts
    def eval(self): self.model.eval(); return self
    def __call__(self, *args, **kwargs):
        self.counts['fallback'] += 1
        return self.model(*args, **kwargs)
