"""Retain every matched BC pilot outcome, including competence floor failures."""
from pathlib import Path
import json
import argparse
from statistics import fmean

HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=HERE)
HERE=p.parse_args().input
rows=[]
for path in sorted(HERE.glob('seed_*/evaluation/world_*.json')):
    value=json.loads(path.read_text())
    for arm,result in value['arms'].items():
        rows.append({'seed':value['seed'],'curriculum':value['curriculum'],'world':value['world'],'arm':arm,
            'R':result['R'],'Q':result['Q'],'hits':result['first_hit_order'],
            'strict_pairs':sum(result['es_pair_evidence'].values()),
            'challenges':len(result['es_challenges']),
            'provider_movement':result['es_provider_decision_movement']})
groups=[]
for curriculum in ['ABCDE','BACDE']:
    for arm in ['O','N','ES']:
        selected=[r for r in rows if r['curriculum']==curriculum and r['arm']==arm]
        if selected:groups.append({'curriculum':curriculum,'arm':arm,'n_worlds':len(selected),
            'n_controllers':len(set(r['seed'] for r in selected)),
            'mean_R':fmean(r['R'] for r in selected),'mean_Q':fmean(r['Q'] for r in selected),
            'strict_pairs':sum(r['strict_pairs'] for r in selected),'challenges':sum(r['challenges'] for r in selected),
            'movement_worlds':sum(r['provider_movement'] for r in selected)})
result={'scope':'two new initialization seeds x two actual BC optimizer curricula; bounded acquisition diagnostic',
    'rows':rows,'groups':groups,'limitations':[
        'BC-only at the retained fixed epoch budget, no DAgger/PPO; not an additional published final-controller replication.',
        'Matched identical training source, initializations and budgets do not ensure equivalent competence.',
        'Teacher trajectories retain original canonical-history context; no claim to remove teacher curriculum history.',
        '4000 post-handoff actions and two worlds per controller are a pilot, not 40/100-world formal acquisition/evaluation.',
        'Zero or low O-anchor competence invalidates an invariance/robustness interpretation.',
        'Curriculum order changes training presentation, not within-trajectory temporal order or evaluation order.']}
(HERE/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(groups,indent=2))
