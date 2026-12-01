"""Candidate only: original collector AST with two explicit execution-only changes."""
import ast
import hashlib
import inspect
import textwrap


def build(module):
    """Return (callable, source proof); never installs or executes a rollout."""
    sampling=textwrap.dedent(inspect.getsource(module._sample_action))
    collection=textwrap.dedent(inspect.getsource(module._collect_rollout))
    sampler=ast.parse(sampling);collector=ast.parse(collection)
    counts={'sample_return':0,'collect_draw':0,'move_input_calls':0,'move_input_assignment':0}
    function=sampler.body[0];assert isinstance(function,ast.FunctionDef) and function.name=='_sample_action'
    returns=[n for n in ast.walk(function) if isinstance(n,ast.Return)]
    assert len(returns)==1
    value=returns[0].value
    assert isinstance(value,ast.Call) and isinstance(value.func,ast.Name) and value.func.id=='int' and len(value.args)==1
    item=value.args[0]
    assert isinstance(item,ast.Call) and isinstance(item.func,ast.Attribute) and item.func.attr=='item' and not item.args and not item.keywords
    draw=item.func.value
    assert isinstance(draw,ast.Call) and isinstance(draw.func,ast.Attribute) and draw.func.attr=='multinomial'
    assert ast.unparse(draw)=="__import__('torch').multinomial(probabilities, 1, generator=generator)"
    returns[0].value=draw;function.name='_sample_action_tensor';function.returns=None;counts['sample_return']=1

    class Collector(ast.NodeTransformer):
        def visit_Call(self,node):
            if isinstance(node.func,ast.Name) and node.func.id=='_move_to_device' and ast.unparse(node)=='_move_to_device(one, device)':
                counts['move_input_calls']+=1;return ast.copy_location(ast.Name(id='_execution_public_gpu_inputs',ctx=ast.Load()),node)
            return self.generic_visit(node)
        def visit_Assign(self,node):
            if len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='draw' and isinstance(node.value,ast.ListComp):
                call=node.value.elt
                assert isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id=='_sample_action'
                call.func.id='_sample_action_tensor';counts['collect_draw']+=1
                # Each original multinomial result has shape[1]; cat retains original list[int].
                return [node,ast.parse('draw = torch.cat(draw, dim=0).cpu().tolist()').body[0]]
            if len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='output':
                calls=[n for n in ast.walk(node.value) if isinstance(n,ast.Call) and ast.unparse(n)=='_move_to_device(one, device)']
                if calls:
                    assert len(calls)==1;counts['move_input_assignment']+=1
                    assignment=ast.parse('_execution_public_gpu_inputs = _move_to_device(one, device)').body[0]
                    return [assignment,self.generic_visit(node)]
            return self.generic_visit(node)
    collector=Collector().visit(collector)
    assert counts=={'sample_return':1,'collect_draw':1,'move_input_calls':2,'move_input_assignment':1},counts
    ast.fix_missing_locations(sampler);ast.fix_missing_locations(collector)
    namespace=dict(module._collect_rollout.__globals__)
    # Sampler and collector are compiled from their original modules' shared global namespace.
    assert module._sample_action.__globals__ is module._collect_rollout.__globals__
    exec(compile(sampler,'<candidate-sampling-extraction-only>','exec'),namespace)
    exec(compile(collector,'<candidate-original-collector-execution-only>','exec'),namespace)
    proof={'candidate_only':True,'installed':False,'original_sampling_sha256':hashlib.sha256(sampling.encode()).hexdigest(),
        'original_collector_sha256':hashlib.sha256(collection.encode()).hexdigest(),'AST_anchor_counts':counts,
        'changes':['defer16_original_multinomial_results_to_one_D2H_list','reuse_one_identical_public_input_transfer'],
        'finite_checks_unchanged':True,'original_reset_hidden_pending_and_update_code_unchanged':True}
    return namespace['_collect_rollout'],proof
