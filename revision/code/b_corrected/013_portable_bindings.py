"""Portable selection of unchanged approved binding functions; not as-run executor."""
import ast
import hashlib
from pathlib import Path
WIDTH = 32
PRIMARY = ('legacy_41101001', 'legacy_41101002',
           *(f'enriched_{i}' for i in range(42110001, 42110005)), 'script')
SECONDARY = tuple(f'{k}_{i}' for k, n in (('archived', 2), ('enriched512', 2), ('continued', 4))
                  for i in range(42110001, 42110001+n))
ACTORS = PRIMARY + SECONDARY
PINNED = {'compact.py':'e419e55b215ca2c386be0d786cef0ead34f48f742fe6a18c6a6d57efe1fdf740'}
def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):
            digest.update(part)
    return digest.hexdigest()

def stage(actor):
    require(actor in ACTORS, ('unknown actor', actor))
    return (0 if actor == 'script' else 4000 if actor.startswith('legacy_')
            else 40000 if actor.startswith('continued_') else 20000)

def manifest():
    panels, jobs = [], []
    maps = list(range(42140000, 42140064))
    acquisition = {str(s): list(range(42130000+1000*s, 42130064+1000*s)) for s in range(4)}
    for actor in ACTORS:
        for prior in ('pro2', 'mean') if actor in PRIMARY else ('pro2',):
            base = f'graph/{actor}/{prior}'
            panels.append(dict(actor=actor, prior=prior, stage=stage(actor), root=base,
                               acquisition=512, evaluation=1280))
            for s in range(4) if actor == 'script' else (None,):
                jobs.append(dict(id=f'{actor}-{prior}' + ('' if s is None else f'-s{s}'),
                                 actor=actor, stage=stage(actor), prior=prior, stream=s,
                                 path=base + ('' if s is None else f'/stream_{s}'),
                                 acquisition=512 if s is None else 128,
                                 evaluation=1280 if s is None else 320))
    require((len(ACTORS), len(panels), len(jobs), len({j['id'] for j in jobs})) == (15,22,28,28),
            'registration count')
    require((sum(j['acquisition'] for j in jobs), sum(j['evaluation'] for j in jobs))
            == (11264, 28160), 'registration totals')
    return dict(schema='b-fixed-width-same-grid-v1', width=WIDTH, ready_batch=32, native_cap=1024,
                command_cap=192, decision_cap=24, acquisition_maps_by_stream=acquisition,
                frozen_maps=maps, acquisition_arms=['N_paired', 'ES_paired'],
                frozen_endpoints=[['initial',0],['N_paired',16],['N_paired',64],
                                  ['ES_paired',16],['ES_paired',64]], panels=panels, jobs=jobs)

def bind_compact(path, namespace):
    """Change only the probability handoff in the audited coordinator."""
    require(sha(path) == PINNED['compact.py'], 'compact source drift')
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name == 'compact']
    require(len(nodes) == 1, 'compact function not found')
    n = nodes[0]
    source = '\n'.join(path.read_text().splitlines()[n.lineno-2:n.end_lineno]) + '\n'
    old = ("        logits = out['policy_logits'][0]\n"
           "        if float_logits:\n"
           "            logits = logits.float()\n"
           "        probs = logits.softmax(-1).cpu().numpy()")
    new = ("        if float_logits:\n"
           "            raise RuntimeError('B-only probability handoff')\n"
           "        probs = out['fixed_probabilities'][0].cpu().numpy()")
    require(source.count(old) == 1 and source.startswith('@torch.inference_mode()'),
            'unexpected compact probability handoff')
    bound = source.replace(old,new)
    exec(compile(bound, '<B-fixed-width-probability-handoff>', 'exec'), namespace)
    return namespace['compact'], hashlib.sha256(bound.encode()).hexdigest()
