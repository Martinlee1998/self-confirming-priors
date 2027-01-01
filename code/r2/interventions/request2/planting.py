"""Attribute the second lookahead ranking to individual omitted-stone graph edges.

All rescores hold the observed second mask, eligible goals and tie draw fixed.
They reconstruct a target choice, not a rollout after deleting an edge.
"""
import argparse
from collections import Counter
import gzip
from itertools import product
import json
from pathlib import Path

PLANT = 'place_plant'
FIT_IDS = range(42110001, 42110005)
ARMS = ('constant_R', 'second_E', 'second_R', 'constant_E')


def active(names, g):
    """Each edge is a directed pair (required goal, blocked goal)."""
    return {(a,b) for (a,b),x,y in zip(product(names, repeat=2),
             g['alpha'], g['beta'], strict=True) if a != b and x > y}


def at_second(names, learned, reset, row):
    d = row['decisions'][1]
    hits = row['first_hit_steps']
    left = {name for name in names if hits.get(name, 1025) > d['start_step']}
    assert left == {name for name,x in d['mask'].items() if not x}
    blocked = {b for a,b in learned if a in left}
    support = [name for name in names if name in left - blocked]
    assert d['ordinary_support'] == support and support and not d['fallback']

    def rank(edges):
        parents = {t:set() for t in left}
        for a,b in edges:
            if a in left and b in left:
                parents[b].add(a)
        unlocks = {j:{t for t,p in parents.items() if p == {j}} for j in support}
        scores = {j:len(u) for j,u in unlocks.items()}
        best = [j for j in support if scores[j] == max(scores.values())]
        return unlocks, scores, best, best[int(d['target_uniform']*len(best))]

    full = rank(learned)
    base = rank(reset)
    assert d['ranking_graph'] == 'E'
    assert full[1:] == (d['new_unlocks'], d['eligible_max'], d['target'])
    return full, base, rank


def load(root, fit, cfg):
    filenames = sorted((root/str(fit)).glob('confirmation_*.jsonl.gz'))
    assert [p.name for p in filenames] == [f'confirmation_{i:02d}.jsonl.gz' for i in range(0,64,6)]
    for path in filenames:
        group = {}
        with gzip.open(path, 'rt', encoding='utf8') as f:
            for line in f:
                r = json.loads(line)
                key = r['seed'],r['stream']
                cells = group.setdefault(key,{})
                assert r['arm'] not in cells
                cells[r['arm']] = r
        for (seed,stream),cells in sorted(group.items()):
            assert set(cells)==set(ARMS)
            ref = cells['constant_R']
            d = ref['decisions'][1]
            for arm,r in cells.items():
                assert r['graph_start']==r['graph_end']==cfg['graphs'][str(stream)]['E']
                assert r['phase']=='evaluation'
                assert all(r[key] == ref[key] for key in (
                    'decision_uniform_sha256', 'primitive_uniform_sha256', 'reset_state_sha256'))
                q = r['decisions'][1]
                assert all(d[k]==q[k] for k in ('target_uniform','mask','start_step','ordinary_support'))
                assert r['actions'][:q['start_step']] == ref['actions'][:d['start_step']]
                assert r['decisions'][0]['target']==ref['decisions'][0]['target']
                assert q['ranking_graph']==arm[-1]
                match = cells['constant_'+arm[-1]]['decisions'][1]
                assert all(q[k]==match[k] for k in ('target','new_unlocks','eligible_max','target_hit'))
                assert q['target_hit']==(r['first_hit_steps'].get(q['target'])==q['end_step'])
            yield (seed,stream),cells

def summarize(inputs,root):
    total = Counter()
    by_fit = {}
    added = Counter()
    patterns = Counter()
    example = None
    hit_totals = {arm: Counter() for arm in ARMS}
    per_fit = {}
    paired = Counter()
    for fit in FIT_IDS:
        cfg = json.loads((inputs/f'{fit}.json').read_bytes())
        assert cfg['fit'] == fit
        names = cfg['targets']
        assert len(set(names)) == len(names) == 22
        graphs = {}
        for s in range(4):
            e,r = [active(names,cfg['graphs'][str(s)][key]) for key in ('E','R')]
            assert r < e
            graphs[s] = e,r
            added.update(b for a,b in e-r if a==PLANT)
        c = Counter()
        hits = {arm: Counter() for arm in ARMS}
        seen = set()
        for key, cells in load(root,fit,cfg):
            seed,s = key
            assert key not in seen
            seen.add(key)
            e,r = graphs[s]
            before = cells['constant_R']
            after = cells['second_E']
            d = before['decisions'][1]
            q = after['decisions'][1]
            full,base,rank = at_second(names,e,r,after)
            assert base[1:] == (d['new_unlocks'], d['eligible_max'], d['target'])
            for arm,row in cells.items():
                events=set(row['first_hit_steps'])
                assert events <= set(names) and len(events)==row['coverage']
                hits[arm].update(events)
                hit_totals[arm].update(events)
            for ref,alt in [('constant_R','second_E'),('second_R','constant_E')]:
                a,b=cells[ref],cells[alt]
                if a['decisions'][1]['target']==b['decisions'][1]['target']:
                    assert a['actions']==b['actions'] and a['first_hit_steps']==b['first_hit_steps']
                label = ref+'_to_'+alt
                paired[label+'_coverage']+= b['coverage']-a['coverage']
                paired[label+'_excluding_planting']+= (b['coverage']-a['coverage']
                    -int(PLANT in b['first_hit_steps'])+int(PLANT in a['first_hit_steps']))
            c['episodes'] += 1
            c['different_target'] += int(full[3] != base[3])
            c['R_plant_requested'] += int(base[3]==PLANT)
            c['E_plant_requested'] += int(full[3]==PLANT)
            c['R_plant_hit_on_request_two'] += int(base[3]==PLANT and d['target_hit'])
            c['E_plant_hit_on_request_two'] += int(full[3]==PLANT and q['target_hit'])
            c['plant_eligible'] += int(PLANT in full[0])
            c['plant_only_winner'] += int(full[2]==[PLANT])
            c['plant_lost'] += int(base[3]==PLANT and full[3]!=PLANT)
            unlocked = full[0].get(PLANT,set())-base[0].get(PLANT,set())
            c['plant_gained_unlock'] += int(bool(unlocked))
            if base[3]==PLANT or full[3]!=PLANT:
                continue
            c['switch'] += 1
            c['switch_sole_best'] += int(full[2]==[PLANT])
            c['switch_R_zero_all'] += int(max(base[1].values())==0)
            c['switch_initial_sapling'] += int(after['decisions'][0]['target']=='collect_sapling')
            c['switch_hit_on_request_two'] += int(q['target_hit'])
            c['switch_R_plant_ever'] += int(PLANT in before['first_hit_steps'])
            c['switch_E_plant_ever'] += int(PLANT in after['first_hit_steps'])
            c['switch_E_wood_ever'] += int('collect_wood' in after['first_hit_steps'])
            c['switch_R_wood_ever'] += int('collect_wood' in before['first_hit_steps'])
            c['switch_E_plant_before_wood'] += int(after['first_hit_steps'].get(PLANT,1025)
                                                    < after['first_hit_steps'].get('collect_wood',0))
            patterns[','.join(sorted(unlocked)) or 'no_added_unlock'] += 1
            for goal in sorted(unlocked):
                assert (PLANT,goal) in e-r
                c['switch_scores_'+goal] += 1
                if rank(e-{(PLANT,goal)})[3] != PLANT:
                    c['switch_depends_on_'+goal] += 1
            if rank(e-{(PLANT,t) for t in unlocked})[3]!=PLANT:
                c['switch_depends_on_added_unlocks'] += 1
            if example is None and unlocked=={'collect_wood'}:
                example = dict(fit=fit,stream=s,seed=seed,first=after['decisions'][0]['target'],
                               completed=[t for t in names if q['mask'][t]],
                               reset_scores=base[1],learned_scores=full[1],
                               reset_target=base[3],learned_target=full[3],
                               planting_hit=q['target_hit'])
        assert seen == set(product(range(42911000,42911064),range(4)))
        per_fit[fit]={a:{n:hits[a][n] for n in names} for a in ARMS}
        by_fit[fit] = c
        total.update(c)
    return dict(added_plant_edges_in_16_graphs=added,
                extra_unlocks_when_switching_to_plant=patterns,counts=total,by_fit=by_fit,
                hit_counts={a:{n:hit_totals[a][n] for n in names} for a in ARMS},
                hit_counts_by_fit=per_fit,paired_differences_in_total_hits=paired,
                first_wood_only_example=example)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','root','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    args = cli.parse_args()
    if not __debug__:
        cli.error('Run without optimization for trace checks.')
    report = summarize(args.inputs,args.root)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report['counts'],indent=2))


if __name__=='__main__':
    main()
