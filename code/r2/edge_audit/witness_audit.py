"""Build order witnesses on disjoint maps before loading B20 evaluation records."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from itertools import permutations
import json
import os
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parents[2]
OUT = Path(os.environ.get('B20_OUT', ROOT / 'outputs/r2/edge_audit')).resolve()
OUT.mkdir(exist_ok=True,parents=True)
INC = ROOT / 'revision_neucom_20261120_incremental'
R3 = ROOT / 'revision_neucom_20261120_round3/experiments/native_types'
AE = INC / 'verification/coupled_control_as_run/coupled_replay_20261120'
B = INC / 'verification/B_control_as_run/capacity_coupled_20261120/graph'
C = INC / 'experiments/request_timing'
PUBLIC = os.environ.get('B20_RELEASE_ROOT')
EVIDENCE_ROOT = Path(PUBLIC).resolve() if PUBLIC else ROOT
if PUBLIC:
    parts = EVIDENCE_ROOT / 'revision_all'
    C = parts/'c/evidence/experiments/request_timing'
    B = parts/'b/evidence/experiments/capacity/graph'
    AE = parts/'ae/evidence/numerical_control'
    R3 = EVIDENCE_ROOT/'revision_round3/round3/evidence/revision_neucom_20261120_round3/experiments/native_types'
TS = tuple('collect_coal collect_diamond collect_drink collect_iron collect_sapling collect_stone collect_wood defeat_skeleton defeat_zombie eat_cow eat_plant make_iron_pickaxe make_iron_sword make_stone_pickaxe make_stone_sword make_wood_pickaxe make_wood_sword place_furnace place_plant place_stone place_table wake_up'.split())
I = {t:i for i,t in enumerate(TS)}
PAIRS = list(permutations(TS, 2))
ST = ('collect_stone', 'place_stone')
ACTORS = [f'enriched_{i}' for i in range(42110001,42110005)]
RULES = ('N_paired', 'ES_paired')
B_EVAL = set(range(42140000,42140064))
B_ACQ = {42130000+1000*s+k for s in range(4) for k in range(64)}


def read(p):
    return p.read_text(encoding='utf8')


def emit(name, obj):
    (OUT/name).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n', encoding='utf8')


def active(g):
    a, b = g['alpha'], g['beta']
    assert len(a)==len(b)==484
    return {(x,y) for x,y in PAIRS if a[I[x]*22+I[y]] / (a[I[x]*22+I[y]] + b[I[x]*22+I[y]]) > .5}


def rows(path):
    with gzip.open(path, 'rt', encoding='utf8') as f:
        for r in f:
            yield json.loads(r)


def scan(item):
    bank, p = item
    order_counts, maps, best = Counter(), set(), {}
    n = 0
    rel = p.relative_to(EVIDENCE_ROOT).as_posix()
    for n,r in enumerate(rows(p),1):
        h = r['first_hits'] if bank.startswith('C_') else r['first_hit_steps']
        seed = r['seed']
        maps.add(seed)
        if bank=='B':
            assert seed in (B_ACQ if r['phase']=='acquisition' else B_EVAL)
        else:
            assert seed not in B_EVAL and seed not in B_ACQ
        assert set(h)<=set(TS) and all(type(v) is int and 1<=v<=len(r['actions'])<=1024 for v in h.values())
        for a,b in permutations(h,2):
            if h[a] < h[b]:
                order_counts[a,b] += 1
                if (a,b) not in best:
                    best[a,b] = dict(bank=bank, source_path=rel, line=n, seed=seed, phase=r.get('phase',bank),
                                     actor=r.get('actor',r.get('fit')), arm=r['arm'], steps=[h[a],h[b]],
                                     action_ids_at_hits=[r['actions'][h[a]-1],r['actions'][h[b]-1]])
    assert n
    return bank, n, maps, best, order_counts


def inputs(include_b=False):
    for panel in ('dev','timing'):
        for p in sorted((C/panel).glob('*/*/rows.jsonl.gz')):
            assert (p.parent/'complete.json').exists()
            yield 'C_'+panel, p
    for p in sorted(R3.glob('*/trajectories.jsonl.gz')):
        assert (p.parent/'complete.json').exists()
        yield 'NT',p
    for p in sorted(AE.glob('formal_*/*/*.jsonl.gz')):
        yield p.parent.parent.name,p
    if include_b:
        for p in sorted(B.rglob('rows.jsonl.gz')):
            assert (p.parent/'complete.json').exists()
            yield 'B', p


def scan_bank(files):
    counts, files_n, maps, best, order_counts = Counter(), Counter(), {}, {}, Counter()
    with ProcessPoolExecutor(max_workers=5) as pool:
        for bank, n, seeds, first, hist in pool.map(scan,files,chunksize=2):
            counts[bank] += n
            files_n[bank] += 1
            maps.setdefault(bank,set()).update(seeds)
            order_counts.update(hist)
            for pair,w in first.items():
                best.setdefault(pair,w)
    bank_info = {k:dict(rows=v,files=files_n[k],maps=len(maps[k]),min_seed=min(maps[k]),max_seed=max(maps[k])) for k,v in counts.items()}
    native_seed=lambda s:hash((s,1))%(2**31-1)
    if 'B' not in maps:
        assert not {native_seed(s) for seeds in maps.values() for s in seeds} & {native_seed(s) for s in B_ACQ | B_EVAL}
    for k,v in bank_info.items():
        print(k,v,flush=True)
    return bank_info, order_counts, best


def snapshots():
    result = []
    for actor in ACTORS:
        d = B/actor/'pro2'
        s = json.loads(read(d/'start.json'))
        assert s['stage']==20000 and s['prior']=='pro2' and s['actor']==actor
        assert tuple(s['target_order'])==TS and set(s['evals'])==B_EVAL
        base = active(s['initial_graph'])
        assert ST not in base
        bykey = {(e['stream'],e['arm'],e['cut']):e['graph'] for e in json.loads(read(d/'frozen_graphs.json'))}
        assert len(bykey)==20
        for stream in range(4):
            assert active(bykey[stream,'initial',0])==base
            for arm in RULES:
                for cut in (16,64):
                    g = bykey[stream,arm,cut]
                    t = active(g)
                    result.append(dict(actor=actor,stream=stream,arm=arm,cut=cut,
                        initial_active=len(base),initial_inactive=462-len(base),final_active=len(t),
                        activated=sorted(t-base),lost=sorted(base-t)))
    assert len(result)==64
    return result


def table(best,hist):
    return [dict(source=a,target=b,forward=hist[a,b],reverse=hist[b,a],
                 order_free=(a,b) in best and (b,a) in best,
                 first_witness=best.get((a,b))) for a,b in PAIRS]


def main():
    paths = list(inputs())
    banks, hist, best = scan_bank(paths)
    assert banks['C_dev']['rows']==15872 and banks['C_timing']['rows']==11*4*2*128 and banks['NT']['rows']==2368
    assert banks['formal_A']['rows']+banks['formal_E']['rows']==91392
    recs = snapshots()
    for r in recs:
        r['drop_edges'] = [e for e in r['activated'] if e in best and e[::-1] in best]
        assert ST not in r['drop_edges']
    emit('independent_witnesses.json',dict(banks=banks, ordered_pairs=table(best,hist)))
    emit('intervention_edges.json', dict(criterion='p0 <= .5 and pK > .5, both strict first-hit orders on disjoint native maps; no B20 map used for witnesses.',banks=banks,records=recs))
    print('INDEPENDENT DROP LIST WRITTEN',flush=True)
    print('unique dropped', sorted(set(e for r in recs for e in r['drop_edges'])),flush=True)
    print('remaining', sorted(set(e for r in recs for e in r['activated'] if e not in r['drop_edges'])),flush=True)
    binfo, extra, more = scan_bank([x for x in inputs(True) if x[0]=='B'])
    assert binfo['B']['rows']==39424
    hist.update(extra)
    for e,w in more.items():
        best.setdefault(e,w)
    emit('descriptive_witnesses.json',dict(banks={**banks,**binfo}, ordered_pairs=table(best,hist)))
    print('additional two-order identities:', sorted(set(e for r in recs for e in r['activated'] if e not in r['drop_edges'] and e in best and e[::-1] in best)),flush=True)


if __name__=='__main__':
    main()
