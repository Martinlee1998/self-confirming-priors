"""Paired test of a single ranking edge at request two on fresh maps."""
import argparse
import csv
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from reduce_transfer import (DONORS, FITS, FP, N_MAPS, STREAMS, graphs_for,
                             read, reconstruct, verify_pairing)

FIRST = 43011000
STAGE = 20000
PLANT, WOOD = 'place_plant', 'collect_wood'
ARMS = ('R', 'W', 'O', 'E', 'A')
CONTRASTS = {
    'W-R': (-1, 1, 0, 0, 0),
    'E-O': (0, 0, -1, 1, 0),
    'O-R': (-1, 0, 1, 0, 0),
    'E-W': (0, -1, 0, 1, 0),
    'interaction': (1, -1, -1, 1, 0),
    'E-R': (-1, 0, 0, 1, 0),
    'A-R': (-1, 0, 0, 0, 1),
    'A-E': (0, 0, 0, -1, 1),
}
BOOTSTRAP_SEED = 20270102
RESAMPLES = 100000


def graph_digests(payload):
    """opening_inputs.py writes one JSON line, with a platform-specific terminator."""
    line = payload.removesuffix(b'\r\n') if payload.endswith(b'\r\n') else payload.removesuffix(b'\n')
    assert payload != line and b'\n' not in line and b'\r' not in line
    return {sha256(line + end).hexdigest() for end in (b'\n', b'\r\n')}


def rankings(config, stream):
    """Exchange just one directed score; eligibility and fallback always use E."""
    graphs = graphs_for(config, stream)
    pair = (PLANT, WOOD)
    for key, base, source in [('W', 'R', 'E'), ('O', 'E', 'R')]:
        prob = graphs[base][1].copy()
        prob[pair] = graphs[source][1][pair]
        incoming = {t: set() for t in config['targets']}
        for (i, j), value in prob.items():
            if value > 0.5:
                incoming[j].add(i)
        graphs[key] = incoming, prob
    return graphs


def rank_at(arm, request):
    if arm == 'A':
        return 'E'
    return arm if request == 2 else 'R'


def checker(configs):
    names = configs[DONORS[0]]['targets']
    assert all(c['fit'] == d and c['targets'] == names for d,c in configs.items())
    matrices = {(d,s): rankings(configs[d],s) for d,s in product(DONORS,STREAMS)}
    added = {k: PLANT in m['E'][0][WOOD] - m['R'][0][WOOD] for k,m in matrices.items()}
    assert sum(added.values()) == 15
    draws = {(s,k): np.random.default_rng([FIRST+k,s,0,41101999]).random(24)
             for s,k in product(STREAMS,range(N_MAPS))}
    tape = {}

    @lru_cache(maxsize=32768)
    def choice(donor, stream, rank, left):
        return reconstruct(names,matrices[donor,stream],'E',rank,left)

    def check(donor,r):
        s,k = r['stream'], r['ordinal']-1
        fingerprints = tuple(r[t] for t in FP)
        assert tape.setdefault((s,k),fingerprints) == fingerprints
        assert r['graph_start'] == r['graph_end'] == configs[donor]['graphs'][str(s)]['E']
        assert r['phase'] == 'evaluation' and not (r['paired_commits'] or r['witnesses'] or r['ES_pair_credits'])
        n,hits,steps = r['native_steps'], r['first_hit_steps'], r['decisions']
        assert 0 < n <= 1024 and n == len(r['actions']) and 0 < len(steps) <= 24
        assert set(hits) <= set(names) and len(hits) == r['coverage']
        assert all(0 < v <= n for v in hits.values())
        pos = 0
        for number,step in enumerate(steps,1):
            rank = rank_at(r['arm'],number)
            u = draws[s,k][number-1]
            assert step['ranking_graph'] == rank and step['target_uniform'] == u
            assert not (step['candidates'] or step['probe'])
            assert step['start_step'] == pos and 0 < step['end_step']-pos <= 192
            assert step['mask'] == {t: hits.get(t,1025) <= pos for t in names}
            left = frozenset(t for t in names if hits.get(t,1025) > pos)
            support,best,scores,fb = choice(donor,s,rank,left)
            assert (step['ordinary_support'],step['eligible_max'],step['new_unlocks'],
                    step['fallback']) == (support,best,scores,fb)
            assert step['target'] == best[int(u*len(best))]
            pos = step['end_step']
            assert step['target_hit'] == (hits.get(step['target']) == pos)
        assert pos == n

    return check,added


def records(home,fit,donor):
    done = read(home/'complete.json')
    assert (done['stage'],done['fit'],done['donor']) == (STAGE,fit,donor)
    files = {i:home/f'confirmation_{i:02d}.jsonl.gz' for i in range(0,N_MAPS,6)}
    assert set(home.glob('confirmation_*.jsonl.gz')) == set(files.values()), home
    total = n = 0
    for i,path in files.items():
        keys = product(range(i,min(i+6,N_MAPS)),STREAMS,ARMS)
        with gzip.open(path,'rt',encoding='utf8') as f:
            for (k,s,a),line in zip(keys,f,strict=True):
                r = json.loads(line)
                assert (r['seed'],r['ordinal'],r['stream'],r['arm']) == (FIRST+k,k+1,s,a), path
                n += 1
                total += r['native_steps']
                yield r
    assert done['steps'] == total and done['confirmation'] == n


def read_panel(root,fit,check,added,names,pins,weights=None):
    base = root/str(STAGE)/str(fit)
    done = read(base/'complete.json')
    assert done['fit'] == fit and done['stage'] == STAGE and done['donors'] == list(DONORS)
    assert done['episodes'] == len(DONORS)*len(STREAMS)*len(ARMS)*N_MAPS
    homes = {d:base/str(d) for d in DONORS}
    contracts = [read(homes[d]/'contract.json') for d in DONORS]
    checkpoint = contracts[0]['checkpoint']
    if weights is not None:
        receipt = read(weights/f'enriched_{fit}'/f'stage_{STAGE}.json')
        assert (receipt['seed'],receipt['updates'],receipt['sha256']) == (fit,STAGE,checkpoint)
    for d,m in zip(DONORS,contracts,strict=True):
        assert (m['stage'],m['fit'],m['donor']) == (STAGE,fit,d)
        assert m['width'] == 32 and m['smoke'] is False and m['banks'] == {'confirmation':FIRST}
        assert m['arms'] == list(ARMS) and m['graph_input'] in pins[d]
        assert len(checkpoint) == 64 and m['checkpoint'] == checkpoint
        assert m['edge_code'] == contracts[0]['edge_code'] and len(m['edge_code']) == 64
    cells = {(d,s,a): dict(stage=STAGE,fit=fit,donor=d,stream=s,arm=a,
                            gate_added=int(added[d,s]),n=0,coverage_sum=0,
                            second_available=0,second_plant=0,
                            **{'hits_'+t:0 for t in names})
             for d,s,a in product(DONORS,STREAMS,ARMS)}
    sources = {d:records(homes[d],fit,d) for d in DONORS}
    shared = 0
    for k,s in product(range(N_MAPS),STREAMS):
        group = {}
        for d,source in sources.items():
            for a in ARMS:
                r = next(source)
                assert (r['seed'],r['stream'],r['arm']) == (FIRST+k,s,a)
                check(d,r)
                group[d,a] = r
                c = cells[d,s,a]
                c['n'] += 1
                c['coverage_sum'] += r['coverage']
                for t in r['first_hit_steps']:
                    c['hits_'+t] += 1
                if len(r['decisions']) >= 2:
                    c['second_available'] += 1
                    c['second_plant'] += int(r['decisions'][1]['target'] == PLANT)
        shared += verify_pairing(group)
    assert all(next(src,None) is None for src in sources.values())
    return list(cells.values()), shared, checkpoint, contracts[0]['edge_code']


def summarize(cells):
    """Average all 16 donated graphs within each of eight recipient policies."""
    lookup = {}
    order = list(product(FITS,DONORS,STREAMS,ARMS))
    goals = sorted(k[5:] for k in cells[0] if k.startswith('hits_'))
    assert len(goals) == 22 and PLANT in goals
    for c in cells:
        key = c['fit'],c['donor'],c['stream'],c['arm']
        assert key not in lookup and c['stage'] == STAGE and c['n'] == N_MAPS, key
        assert 0 <= c['second_plant'] <= c['second_available'] <= N_MAPS
        assert all(0 <= c['hits_'+t] <= N_MAPS for t in goals)
        assert c['coverage_sum'] == sum(c['hits_'+t] for t in goals)
        lookup[key] = c
    assert set(lookup) == set(order), 'Incomplete or unexpected cells'
    for d,s in product(DONORS,STREAMS):
        assert len({lookup[f,d,s,a]['gate_added'] for f,a in product(FITS,ARMS)}) == 1
    for f,d,s in product(FITS,DONORS,STREAMS):
        assert len({lookup[f,d,s,a]['second_available'] for a in ARMS[:4]}) == 1
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(FITS),size=(RESAMPLES,len(FITS)))

    def array(field):
        shape = (len(FITS),len(DONORS),len(STREAMS),len(ARMS))
        return np.array([lookup[k][field] for k in order]).reshape(shape).mean(axis=2)/N_MAPS

    def estimate(v):
        per_fit = v.mean(axis=1)
        limits = np.quantile(per_fit[draws].mean(axis=1),[.025,.975],method='linear')
        return dict(mean=float(per_fit.mean()),interval=limits.tolist(),
                    by_fit=dict(zip(FITS,per_fit.tolist())),
                    by_donor=dict(zip(DONORS,v.mean(axis=0).tolist())),
                    positive=int(sum(per_fit>0)),negative=int(sum(per_fit<0)),
                    tied=int(sum(per_fit==0)))

    def contrasts(v):
        delta = {k:v @ w for k,w in CONTRASTS.items()}
        assert np.array_equal(delta['interaction'],delta['E-O']-delta['W-R'])
        assert np.array_equal(delta['E-R'],delta['E-W']+delta['W-R'])
        assert np.array_equal(delta['A-R'],delta['E-R']+delta['A-E'])
        return dict(coverage={a:estimate(v[:,:,i]) for i,a in enumerate(ARMS)},
                    effects={k:estimate(x) for k,x in delta.items()})

    coverage = array('coverage_sum')
    counts = {}
    for a in ARMS:
        subset = [c for c in cells if c['arm']==a]
        counts[a] = {k:sum(c[k] for c in subset) for k in
                     ('n','coverage_sum','second_available','second_plant')}
        counts[a]['hits'] = {t:sum(c['hits_'+t] for c in subset) for t in goals}
    return dict(stage=STAGE,fits=FITS,donors=DONORS,maps=[FIRST,FIRST+N_MAPS-1],
                streams=list(STREAMS),arms=ARMS,primary='W-R',unit='recipient training path',
                pairing='Frozen graphs and maps held fixed.',resamples=RESAMPLES,
                bootstrap_seed=BOOTSTRAP_SEED,interval='95% linear percentiles',
                episodes=sum(c['n'] for c in cells),counts=counts,
                excluding_planting=contrasts(coverage-array('hits_'+PLANT)),**contrasts(coverage))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--weights',type=Path,help='Also match stage receipts in the transfer_fits directory')
    p.add_argument('--check-fit',type=int,choices=FITS)
    p.add_argument('--out',type=Path)
    a = p.parse_args()
    if not __debug__:
        p.error('Enable assertions for record validation')
    if not a.check_fit and not a.out:
        p.error('Specify --out for a complete panel')
    inputs = {d:(a.inputs/f'{d}.json').read_bytes() for d in DONORS}
    configs = {d:json.loads(payload) for d,payload in inputs.items()}
    pins = {d:graph_digests(payload) for d,payload in inputs.items()}
    targets = configs[DONORS[0]]['targets']
    check,added = checker(configs)
    rows,checkpoints,codes,shared = [],set(),set(),0
    for fit in ((a.check_fit,) if a.check_fit else FITS):
        cells,n,checkpoint,code = read_panel(a.root,fit,check,added,targets,pins,a.weights)
        assert checkpoint not in checkpoints, ('Repeated recipient weights',fit)
        checkpoints.add(checkpoint)
        codes.add(code)
        assert len(codes)==1, 'Mixed runner versions'
        rows.extend(cells)
        shared += n
        print(fit,'verified episodes:',sum(c['n'] for c in cells),flush=True)
    if a.check_fit:
        return
    stats = summarize(rows)
    stats['matched_prefixes'] = shared
    a.out.mkdir(exist_ok=True,parents=True)
    with (a.out/'cells.csv').open('w',encoding='utf8',newline='') as f:
        w = csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    (a.out/'effects.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n',encoding='utf8')
    for key,metric in stats['effects'].items():
        print(key,metric['mean'],metric['interval'])


if __name__ == '__main__':
    main()
