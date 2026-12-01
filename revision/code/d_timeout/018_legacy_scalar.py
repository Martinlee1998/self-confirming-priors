"""Definition 4 implementation; immutable graph-free uniform paired control."""
import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


class Trigger:
    def __init__(self, kappa=1):
        self.kappa = kappa
        self.reset()

    def reset(self):
        self.key, self.count = None, 0

    def finish(self, start_mask, end_mask, target, timeout, challenge=False):
        if challenge or not timeout or start_mask != end_mask:
            self.reset()
            return
        key = (tuple(start_mask), target)
        self.count = self.count + 1 if self.key == key else 1
        self.key = key

    def choose(self, provider, mask, uniform, targets):
        bits = tuple(mask[t] for t in targets)
        if self.count >= self.kappa and self.key[0] == bits:
            blocker = targets.index(self.key[1])
            candidates = [j for j, t in enumerate(targets) if not mask[t] and
                          [i for i, s in enumerate(targets) if i != j and not mask[s]
                           and provider.graph.probability(i, j) > .5] == [blocker]]
            if candidates:
                self.reset()
                return targets[candidates[min(int(uniform * len(candidates)), len(candidates)-1)]], True
        target = provider.select(mask, 0, uniform)
        if self.key is not None and self.key[1] != target:
            self.reset()
        return target, False


def load_base(prior):
    root = Path(os.environ['MEND_EXPERIMENT_ROOT'])
    name = 'pc3_v13_evidence_seeking_20260827' if prior == 'P2' else 'pc3_v15_p1_evidence_seeking_20260828'
    filename = 'run_evidence_seeking.py' if prior == 'P2' else 'run_p1_evidence_seeking.py'
    spec = importlib.util.spec_from_file_location('frozen_base', root / name / 'src' / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run_arm(base, model, handoff, provider, device, tu, au, arm, kappa, target_window=1000):
    import torch
    from experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.live_adapter import LiveObservableAdapter
    targets = base.TARGETS
    adapter = LiveObservableAdapter()
    achieved = base._achievement_state(handoff.achievements)
    hits = {t: None for t in targets}
    order, windows = [], []
    trigger = Trigger(kappa)
    def select(mask, u):
        if arm in {'N','FROZEN_DTC','FROZEN_N'}:
            return provider.select(mask, 0, u), False
        if arm == 'UNIFORM':
            unfinished = [t for t in targets if not mask[t]]
            return (unfinished[min(int(u * len(unfinished)), len(unfinished)-1)] if unfinished else None), False
        return trigger.choose(provider, mask, u, targets)
    target, challenge = select(achieved, float(tu[0]))
    start_mask = tuple(achieved[t] for t in targets)
    hidden = model.initial_hidden(1, device=device)
    previous, age, count, reward_total = -1, 0, 0, 0.
    counts = {t: 0 for t in targets}
    model.eval()
    started = time.monotonic()
    with torch.no_grad():
        for step in range(base.HORIZON):
            if target is None:
                break
            observable = adapter.capture(handoff, prev_action=previous)
            inputs = base._online_inputs(observable, target=target,
                age=float(np.float32(min(age, base.TARGET_WINDOW)/base.TARGET_WINDOW)), episode_boundary=step == 0)
            output = model(**base._move_to_device(inputs, device), hidden=hidden)
            probabilities = output['policy_logits'][0, 0].softmax(-1)
            if not torch.isfinite(probabilities).all():
                raise RuntimeError('nonfinite policy')
            action = base._inverse_cdf(probabilities, float(au[step]))
            hidden = output['final_hidden']
            _, reward, done, _ = handoff.step(action)
            reward_total += float(reward)
            previous = action
            age += 1
            count += 1
            counts[target] += 1
            after = base._achievement_state(handoff.achievements)
            new = [t for t in targets if after[t] and hits[t] is None]
            for t in new:
                hits[t] = step+1
                if arm in {'DTC','N'}:
                    provider.observe_first_hit(t, tuple(order))
            order.extend(new)
            terminal = bool(done) or bool(handoff.terminal)
            timeout = count == target_window and target not in new and not terminal
            boundary = target in new or count == target_window or terminal or step+1 == base.HORIZON
            if boundary:
                if arm in {'DTC','N'} and (count == target_window or terminal):
                    provider.update()
                windows.append(dict(target=target, challenge=challenge, actions=count, timeout=timeout,
                    start_mask=start_mask, end_mask=tuple(after[t] for t in targets), end_step=step+1))
                trigger.finish(start_mask, tuple(after[t] for t in targets), target, timeout, challenge)
                if not terminal and step+1 < base.HORIZON:
                    target, challenge = select(after, float(tu[step+1]))
                    start_mask = tuple(after[t] for t in targets)
                    age, count = 0, 0
            achieved = after
            if terminal:
                break
    if arm in {'DTC','N'}:
        provider.update()
    return dict(step_count=step+1, final_achievements=achieved, first_hit_steps=hits,
        first_hit_order=order, windows=windows, target_action_counts=counts,
        R=base._canonical_depth(achieved)/len(targets), native_return=reward_total,
        wall_seconds=time.monotonic()-started, optimizer_steps=0,
        challenges=sum(w['challenge'] for w in windows),
        challenge_actions=sum(w['actions'] for w in windows if w['challenge']))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--prior', choices=['P1','P2'], required=True)
    p.add_argument('--controller', type=int, required=True)
    p.add_argument('--stream', type=int, default=0)
    p.add_argument('--worlds', type=int, default=40)
    p.add_argument('--kappa', type=int, default=1)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--phase', choices=['acquire','evaluate'], default='acquire')
    p.add_argument('--target-window', type=int, choices=[100,1000], default=1000)
    args = p.parse_args()
    assert args.kappa >= 1
    base = load_base(args.prior)
    import torch
    torch.set_num_threads(1)
    from experiments.alpagd_rl.formal_20260810.pc3_long_horizon.handoff import open_arm_handoffs
    device = torch.device(args.device)
    model = base._final_checkpoint_model(checkpoint=base._checkpoint(args.controller), controller_seed=args.controller, device=device)
    graph = base._initial_corrupt_graph()
    natural_graph = copy.deepcopy(graph)
    chain_root = args.output / args.prior / f'controller_{args.controller}' / f'stream_{args.stream}'
    if args.phase == 'evaluate':
        final = chain_root / f"world_{base._worlds('acquisition')[-1]}.json"
        final_row = json.loads(final.read_text())
        graph = base.v11.GraphState.from_json(final_row['graph_after'])
        natural_graph = base.v11.GraphState.from_json(final_row['natural_graph_after'])
    bank_phase = 'acquisition' if args.phase == 'acquire' else 'evaluation'
    for world in base._worlds(bank_phase)[:args.worlds]:
        path = (chain_root if args.phase == 'acquire' else chain_root / 'evaluation') / f'world_{world}.json'
        if path.exists():
            old = json.loads(path.read_text())
            assert old['identity'] == [args.prior,args.controller,args.stream,world,args.kappa]
            graph = base.v11.GraphState.from_json(old['graph_after'])
            if args.phase == 'acquire':
                natural_graph = base.v11.GraphState.from_json(old['natural_graph_after'])
            continue
        kind = 11 if args.phase == 'acquire' else 21
        tu, au = base._uniforms(args.controller,world,args.stream,kind), base._uniforms(args.controller,world,args.stream,kind+1)
        before = graph.to_json()
        arm_names = ('DTC','N','UNIFORM') if args.phase == 'acquire' else ('FROZEN_DTC','FROZEN_N','UNIFORM')
        _, handoffs = open_arm_handoffs(world, arm_names)
        try:
            arms = {arm: run_arm(base,model,handoffs[arm],base.v11.TargetProvider(graph if arm == 'DTC' else natural_graph if arm in {'N','FROZEN_N'} else copy.deepcopy(graph),mutable=arm in {'DTC','N'}),device,tu,au,arm,args.kappa,args.target_window) for arm in arm_names}
        finally:
            for handoff in handoffs.values(): handoff.close()
        if args.phase == 'evaluate':
            assert graph.to_json() == before
        value = dict(schema='neucom-dtc-v2-historical-flush' if args.target_window==1000 else 'neucom-dtc-v3-exploratory-window100',phase=args.phase,identity=[args.prior,args.controller,args.stream,world,args.kappa],
            arms=arms, graph_before=before,graph_after=graph.to_json(),uniform_fixed=True,
            natural_graph_after=natural_graph.to_json(),target_window=args.target_window,age_normalization=1000,flush_policy='target_window_or_terminal_or_world_end_only',
            frozen_checkpoint=str(base._checkpoint(args.controller)), matching_bank=str(base.__file__))
        base._atomic_json(value,path)
        print(json.dumps(dict(world=world,prior=args.prior,controller=args.controller,stream=args.stream,
            challenges=arms[arm_names[0]]['challenges'],dtc_R=arms[arm_names[0]]['R'],uniform_R=arms['UNIFORM']['R'])),flush=True)


if __name__ == '__main__': main()
