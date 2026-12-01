"""Extension-only, fail-closed priority changes over read-only old kernels."""
import inspect,textwrap,hashlib
import four_controller_ppo as original_ppo

class PriorityEnvSlot(original_ppo.V10PPOEnvSlot):
    # Explicit reset argument crosses forkserver/spawn; never assume mutated
    # parent module globals are inherited by real environment subprocesses.
    def __init__(self,world_seed,ordinal,stream,priority):
        self.extension_priority=tuple(priority)
        super().__init__(world_seed,ordinal,stream)
        first=next((code for code in self.extension_priority if self.handoff.achievements.get(original_ppo.TEACHER_TARGETS[code],0)<=0),None)
        if first!=self.extension_priority[0]:
            self.close();raise original_ppo.RealPPOError('fresh extension PPO frontier differs from expected first priority')
    def replay_actions(self,actions):
        receipt=super().replay_actions(actions)
        receipt['achieved22']=tuple(int(self.handoff.achievements.get(name,0)>0) for name in original_ppo.CANONICAL_ACHIEVEMENT_IDS)
        return receipt

def replace_function(module,name,replacements):
    before=textwrap.dedent(inspect.getsource(getattr(module,name)))
    after=before
    for old,new in replacements:
        if after.count(old)!=1:raise RuntimeError(f'Unexpected original source shape: {module.__name__}.{name}: {old}')
        after=after.replace(old,new)
    exec(compile(after,f'<extension-priority:{module.__name__}.{name}>','exec'),module.__dict__)
    return {'module':module.__name__,'function':name,'original_sha256':hashlib.sha256(before.encode()).hexdigest(),'extension_sha256':hashlib.sha256(after.encode()).hexdigest()}

def patch_dagger(module,priority):
    module.EXTENSION_PRIORITY=tuple(priority)
    if getattr(module,'_extension_priority_patched',False):return []
    receipt=replace_function(module,'_collect_one_rollout',[
        ('if current_target != "A":','if current_target != EXTENSION_PRIORITY[0]:'),
        ('"a fresh full-chain DAgger world did not begin at target A"','f"fresh full-chain DAgger expected first priority {EXTENSION_PRIORITY[0]}"')])
    module._extension_priority_patched=True
    return [receipt]

def patch_wiring(module,priority):
    module.EXTENSION_PRIORITY=tuple(priority)
    if getattr(module,'_extension_wiring_patched',False):return []
    receipt=replace_function(module,'run_development_wiring',[
        ('if target != "A":','if target != EXTENSION_PRIORITY[0]:'),
        ('"fresh r1 wiring handoff did not expose target A"','f"fresh r1 wiring expected {EXTENSION_PRIORITY[0]}"')])
    module._extension_wiring_patched=True
    return [receipt]

def patch_ppo(module,priority):
    module.EXTENSION_PRIORITY=tuple(priority)
    if getattr(module,'_extension_priority_patched',False):return []
    receipts=[replace_function(module,'_allocate_worker',[
        ('backend.reset_args(worker, world_seed, int(reset_index), int(reset_index))','backend.reset_args(worker, world_seed, int(reset_index), int(reset_index), EXTENSION_PRIORITY)'),
        ('target="A",','target=EXTENSION_PRIORITY[0],'),
        ('scheduler=CorrectTrainingScheduler().activate("A"),','scheduler=CorrectTrainingScheduler().activate(EXTENSION_PRIORITY[0]),')])]
    receipts.append(replace_function(module,'_restore_workers',[
        ('backend.reset_args(worker, expected_world, reset_index, reset_index)','backend.reset_args(worker, expected_world, reset_index, reset_index, EXTENSION_PRIORITY)'),
        ('states.append(WorkerRuntime(','if _frontier_target(receipt["achieved22"]) != target:\n            raise RealPPOError("restored public frontier disagrees with checkpoint target/priority")\n        states.append(WorkerRuntime(')]))
    module.V10PPOEnvSlot=PriorityEnvSlot
    module._extension_priority_patched=True
    return receipts
