"""Active native22 recurrent lanes, with copy-once removal of stopped hidden rows."""
import time

import numpy as np
import torch


@torch.inference_mode()
def compact(model, episodes, engine, *, device='cuda', float_logits=False):
    begun = time.monotonic()
    cells = list(episodes)
    samples = [ep.actor_input() for ep in cells]
    hidden = model.initial_hidden(len(cells), device=device)
    forwards = actions = 0
    while cells:
        feed = {k: torch.from_numpy(np.stack([r[k] for r in samples])[None]).to(device) for k in samples[0]}
        out = engine.policy_forward(model, feed, hidden)
        hidden = out['final_hidden']
        logits = out['policy_logits'][0]
        if float_logits:
            logits = logits.float()
        probs = logits.softmax(-1).cpu().numpy()
        draws = [float(ep.au[len(ep.actions)]) for ep in cells]
        forwards += 1
        actions += len(cells)
        survivors = []
        for i, (ep, action) in enumerate(zip(cells, engine.inverse_cdf(probs, draws))):
            ep.step(int(action))
            if not ep.stop:
                survivors.append(i)
                samples[i] = ep.actor_input()
        if len(survivors) != len(cells):
            if survivors:
                hidden = hidden.index_select(0, torch.as_tensor(survivors, device=device))
            cells = [cells[i] for i in survivors]
            samples = [samples[i] for i in survivors]
    assert actions == sum(len(x.actions) for x in episodes)
    return [x.result() for x in episodes], dict(forward_calls=forwards, forward_rows=actions,
                                                inference_loop_seconds=time.monotonic()-begun)


def request_batch(timing, model, specs):
    return compact(model, [timing.Trial(sp) for sp in specs], timing.e, float_logits=True)


def graph_batch(engine, model, specs, soft, device='cuda'):
    return compact(model, [engine.Episode(sp, soft) for sp in specs], engine, device=device)
