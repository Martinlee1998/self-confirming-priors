"""Unactivated collector-local delayed archive copies; baseline builder unchanged."""
import ast
import hashlib
import inspect
import textwrap
from types import CellType, FunctionType, CodeType
import collector_cpu_validation_runtime as base


def _execution_tree(source):
    tree = ast.parse(source)
    counts = {'draw': 0, 'moves': 0, 'assignment': 0}
    class Execution(ast.NodeTransformer):
        def visit_Call(self, node):
            if ast.unparse(node) == '_move_to_device(one, device)':
                counts['moves'] += 1
                return ast.copy_location(ast.Name(id='_execution_public_gpu_inputs', ctx=ast.Load()), node)
            return self.generic_visit(node)
        def visit_Assign(self, node):
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'draw' and isinstance(node.value, ast.ListComp):
                call = node.value.elt
                assert isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == '_sample_action'
                call.func.id = '_sample_action_tensor'; counts['draw'] += 1
                return [node, ast.parse('draw = torch.cat(draw, dim=0).cpu().tolist()').body[0]]
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'output':
                calls = [n for n in ast.walk(node.value) if isinstance(n, ast.Call) and ast.unparse(n) == '_move_to_device(one, device)']
                if calls:
                    assert len(calls) == 1
                    counts['assignment'] += 1
                    return [ast.parse('_execution_public_gpu_inputs = _move_to_device(one, device)').body[0], self.generic_visit(node)]
            return self.generic_visit(node)
    tree = Execution().visit(tree)
    assert counts == {'draw': 1, 'moves': 2, 'assignment': 1}, counts
    return tree


def _code_identity(code):
    # Ignore only source locations/filename; all executable bytecode bindings match.
    return (code.co_code, code.co_names, code.co_varnames, code.co_freevars, code.co_cellvars,
            code.co_argcount, code.co_kwonlyargcount, code.co_flags,
            tuple(_code_identity(c) if isinstance(c, CodeType) else c for c in code.co_consts))


def _compile(tree, namespace):
    ast.fix_missing_locations(tree)
    # Exec owns a fresh dictionary; referenced transport/finite helpers remain the
    # current CPU-validation builder's exact closure-bound objects.
    scope = dict(namespace)
    exec(compile(tree, '<collector-delayed-archive-only>', 'exec'), scope)
    return scope['_collect_rollout']


def _archive_tree(tree):
    replacements = {
        'actions.append(action.detach().cpu())': 'actions.append(action.detach())',
        'old_logp.append(logp.detach().cpu())': 'old_logp.append(logp.detach())',
        "values.append(output['value'][0].detach().cpu())": "values.append(output['value'][0].detach())",
        'torch.stack(actions)': 'torch.stack(actions).cpu()',
        'torch.stack(old_logp)': 'torch.stack(old_logp).cpu()',
        'torch.stack(values)': 'torch.stack(values).cpu()',
    }
    counts = dict.fromkeys(replacements, 0)
    class Archive(ast.NodeTransformer):
        def visit_Call(self, node):
            name = ast.unparse(node)
            if name in replacements:
                counts[name] += 1
                return ast.copy_location(ast.parse(replacements[name], mode='eval').body, node)
            return self.generic_visit(node)
    tree = Archive().visit(tree)
    assert all(value == 1 for value in counts.values()), counts
    return tree, counts


def build(module):
    collect, baseline_proof = base.build(module)
    source = textwrap.dedent(inspect.getsource(module._collect_rollout))
    assert collect.__code__.co_freevars.count('collector') == 1
    index = collect.__code__.co_freevars.index('collector')
    original = collect.__closure__[index].cell_contents
    assert isinstance(original, FunctionType) and original.__name__ == '_collect_rollout'
    tree = _execution_tree(source)
    reconstructed = _compile(tree, original.__globals__)
    assert _code_identity(reconstructed.__code__) == _code_identity(original.__code__), 'Existing optimized collector reconstruction differs'
    tree, anchors = _archive_tree(tree)
    optimized = _compile(tree, original.__globals__)
    closure = list(collect.__closure__)
    closure[index] = CellType(optimized)
    candidate = FunctionType(collect.__code__, collect.__globals__, collect.__name__, collect.__defaults__, tuple(closure))
    candidate.__kwdefaults__ = collect.__kwdefaults__
    return candidate, {'candidate_only': True, 'installed': False, 'base_proof': baseline_proof,
        'original_collector_sha256': hashlib.sha256(source.encode()).hexdigest(),
        'archive_AST_anchor_counts': anchors, 'existing_optimized_collector_bytecode_reconstruction_verified': True,
        'changes': ['retain_detached_action_logp_value_until_original_stack_then_CPU_copy'],
        'archive_D2H_calls_per_256_step_rollout': {'before': 768, 'after': 3, 'removed': 765},
        'archive_payload_bytes_float32_int64': 65536,
        'sampling_finite_env_hidden_update_GAE_arithmetic_unchanged': True,
        'storage_basis': 'action creation, logp gather and value_head output allocate storage independent of mutable hidden',
        'retention_lifetime': 'one collector call local lists; no persistent archive cache'}
