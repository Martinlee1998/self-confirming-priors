"""Independent per-request reconstruction and fit-level paired effects."""
import argparse
from collections import Counter
import csv
import gzip
from itertools import product, combinations
import json
import math
from pathlib import Path

import numpy as np

FITS = tuple(range(42110001,42110005))
CONSTANT = ('constant_R', 'constant_E')
ARMS = ('constant_R', 'second_E', 'second_R', 'constant_E')
CONTRASTS = {
    'second_given_R': (-1, 1, 0, 0),
    'second_given_E': (0, 0,-1, 1),
    'others_given_R': (-1, 0, 1, 0),
    'others_given_E': (0,-1, 0, 1),
    'total': (-1, 0, 0, 1),
    'interaction': (1,-1,-1, 1)
}
TAPES = ('reset_state_sha256','reset_rgb_sha256','primitive_uniform_sha256',
         'decision_uniform_sha256')


def rows(directory,bank):
    for path in sorted(directory.glob(bank+'_*.jsonl.gz')):
        with gzip.open(path,'rt',encoding='utf8') as stream:
            for line in stream:
                yield json.loads(line)


def ranking(arm,number):
    if arm in CONSTANT:
        return arm[-1]
    assert arm in ARMS
    if number==2:
        return arm[-1]
    return 'R' if arm=='second_E' else 'E'


def decode(config,stream):
    names=config['targets']
    assert len(set(names))==len(names)==22
    maps={}
    for key,g in config['graphs'][str(stream)].items():
        assert len(g['alpha'])==len(g['beta'])==484
        probs={(x,t):a/(a+b) for (x,t),a,b in zip(product(names,repeat=2),
               g['alpha'],g['beta'],strict=True) if x!=t}
        parents={t:{x for x in names if x!=t and probs[x,t]>.5} for t in names}
        maps[key]=parents,probs
    assert all(maps['R'][0][t]<=maps['E'][0][t] for t in names)
    return maps


def score(names,maps,remaining,rank):
    lock,prob=maps['E']
    active=maps[rank][0]
    roots=[t for t in names if t in remaining and not lock[t]&remaining]
    if not roots:
        costs={t:sum(prob[x,t] for x in names if x!=t and x in remaining)
               for t in names if t in remaining}
        value=min(costs.values())
        support=[t for t,c in costs.items() if math.isclose(c,value,abs_tol=1e-12)]
        return support,{},support,True

    def free(left):
        return {t for t in left if not active[t]&left}

    now=free(remaining)
    scores={t:len(free(remaining-{t})-now) for t in roots}
    best=[t for t in roots if scores[t]==max(scores.values())]
    return roots,scores,best,False


def check_row(row,cfg,maps):
    name=row['arm']
    names=cfg['targets']
    s=row['stream']
    assert row['graph_start']==row['graph_end']==cfg['graphs'][str(s)]['E']
    assert row['phase']=='evaluation'
    assert all(not row[k] for k in ('paired_commits','witnesses','ES_pair_credits'))
    n=row['native_steps']
    hits=row['first_hit_steps']
    ds=row['decisions']
    assert 1<=len(ds)<=24 and len(row['actions'])==n and 1<=n<=1024
    assert set(hits)<=set(names) and len(hits)==row['coverage']
    assert all(1<=k<=n for k in hits.values())
    draws=np.random.default_rng([row['seed'],s,0,41101999]).random(24)
    prev=0
    for i,d in enumerate(ds,1):
        assert d['start_step']==prev and 0<d['end_step']-prev<=192
        assert not d['probe'] and not d['candidates']
        assert d['mask']=={t:hits.get(t,1025)<=prev for t in names}
        key=ranking(name,i)
        assert key==d['ranking_graph']
        left={t for t in names if not d['mask'][t]}
        support,scores,best,fb=score(names,maps,left,key)
        assert d['ordinary_support']==support and d['new_unlocks']==scores
        assert d['eligible_max']==best and d['fallback']==fb
        assert draws[i-1]==d['target_uniform']
        assert best[int(draws[i-1]*len(best))]==d['target']
        prev=d['end_step']
        assert d['target_hit']==(hits.get(d['target'])==prev)
    assert prev==n


def replay_diff(new,old):
    # Per-worker runtime and the number of ordering corrections are not game state.
    def normalize(row):
        result={k:v for k,v in row.items() if k not in ('seconds','stable_reorders','arm')}
        result['decisions']=[{k:v for k,v in d.items() if k!='ranking_graph'}
                             for d in row['decisions']]
        return result
    a,b=normalize(new),normalize(old)
    return sorted(k for k in set(a)|set(b) if k not in a or k not in b or a[k]!=b[k])


def check_pairing(group):
    assert len({tuple(r[k] for k in TAPES) for r in group.values()})==1
    assert len({r['decisions'][0]['target'] for r in group.values()})==1
    differences=[]
    for l,r in combinations(group,2):
        x,y=group[l],group[r]
        a,b=x['decisions'],y['decisions']
        for i in range(min(len(a),len(b))):
            u,v=a[i],b[i]
            if u['target']!=v['target']:
                break
            keyfields=('start_step','end_step','reason','target_hit')
            until=u['end_step']
            if any(u[k]!=v[k] for k in keyfields) or x['actions'][:until]!=y['actions'][:until]:
                differences.append([l,r,i+1])
                break
        else:
            if len(a)!=len(b) or x['first_hit_steps']!=y['first_hit_steps']:
                differences.append([l,r,min(len(a),len(b))])
    return differences

def one_fit(fit,home,old,cfg,errors):
    info=json.loads((home/'contract.json').read_bytes())
    ref=json.loads((old/'contract.json').read_bytes())
    assert info['width']==ref['width']==32 and not info['smoke'] and not ref['smoke']
    assert cfg['fit']==info['fit']==ref['fit']==fit
    assert info['checkpoint']==cfg['checkpoint']==ref['checkpoint']
    assert info['banks']==dict(replay=42711000,confirmation=42911000)
    assert info['arms']==dict(replay=list(CONSTANT),confirmation=list(ARMS))
    done=json.loads((home/'complete.json').read_bytes())
    assert done['replay']==512 and done['confirmation']==1024
    matrices={s:decode(cfg,s) for s in range(4)}
    names=cfg['targets']
    for pair in matrices.values():
        assert score(names,pair,set(names),'R')[2]==score(names,pair,set(names),'E')[2]
    old_controls={}
    for obj in rows(old,'confirmation'):
        if obj['arm'] in ('lock_E_rank_E','lock_E_rank_R'):
            k=(obj['seed'],obj['stream'],'constant_'+obj['arm'][-1])
            assert k not in old_controls
            old_controls[k]=obj
    assert len(old_controls)==512
    results=[]
    for bank,base,arms in (('replay',42711000,CONSTANT),('confirmation',42911000,ARMS)):
        recs={}
        for obj in rows(home,bank):
            seq=obj['seed'],obj['stream'],obj['arm']
            assert obj['ordinal']==obj['seed']-base+1 and seq not in recs
            check_row(obj,cfg,matrices[obj['stream']])
            recs[seq]=obj
            if bank=='replay':
                diff=replay_diff(obj,old_controls.pop(seq))
                if diff:
                    errors.append(dict(fit=fit,bank=bank,key=list(seq),fields=diff))
        assert set(recs)==set(product(range(base,base+64),range(4),arms))
        for seed,s in product(range(base,base+64),range(4)):
            group={a:recs[seed,s,a] for a in arms}
            diffs=check_pairing(group)
            if diffs:
                errors.append(dict(fit=fit,bank=bank,key=[seed,s],prefix=diffs))
            if bank=='replay':
                continue
            for a,r in group.items():
                ds=r['decisions']
                hits=r['first_hit_steps']
                results.append(dict(fit=fit,seed=seed,stream=s,arm=a,coverage=len(hits),
                    first=ds[0]['target'],second=ds[1]['target'] if len(ds)>1 else '',
                    requests=len(ds),plant=int('place_plant' in hits),
                    wood_pickaxe=int('make_wood_pickaxe' in hits),
                    collect_stone=int('collect_stone' in hits),placement=int('place_stone' in hits)))
    assert not old_controls
    return results,info['request2_code']


def aggregate(records):
    samples=np.asarray(list(product(range(4),repeat=4)))
    def effect(x):
        means=x[samples].mean(axis=1)
        return dict(by_fit=x.tolist(),mean=float(x.mean()),
                    interval=np.quantile(means,[.025,.975]).tolist())
    cells=Counter()
    totals={a:Counter() for a in ARMS}
    second={a:Counter() for a in ARMS}
    groups={}
    for r in records:
        fit,arm,key=r['fit'],r['arm'],(r['fit'],r['seed'],r['stream'])
        assert arm not in groups.setdefault(key,{})
        groups[key][arm]=r
        totals[arm].update({k:r[k] for k in ('coverage','requests','plant','wood_pickaxe',
                                             'collect_stone','placement')})
        cells[fit,arm]+=r['coverage']
        second[arm][r['second'] or 'no_request']+=1
    assert set(groups)==set(product(FITS,range(42911000,42911064),range(4)))
    diagnostics=Counter()
    for g in groups.values():
        assert set(g)==set(ARMS)
        assert len({r['first'] for r in g.values()})==1
        assert len({bool(r['second']) for r in g.values()})==1
        u,v=g['constant_R']['second'],g['constant_E']['second']
        assert g['second_E']['second']==v and g['second_R']['second']==u
        diagnostics['matched']+=1
        diagnostics['has_request2']+=int(bool(u))
        diagnostics['changed_request2']+=int(u!=v)
        diagnostics['switched_to_planting']+=int(u!=v and v=='place_plant')
    matrix=np.array([[cells[f,a] for a in ARMS] for f in FITS])/256
    effects={k:effect(matrix@v) for k,v in CONTRASTS.items()}
    return dict(fits=list(FITS),counts=totals,second=second,diagnostics=diagnostics,
                coverage={a:effect(matrix[:,i]) for i,a in enumerate(ARMS)},effects=effects)


def main(args):
    results=[]
    errors=[]
    scripts=set()
    for f in [args.check_fit] if args.check_fit else FITS:
        config=json.loads((args.inputs/f'{f}.json').read_bytes())
        rows_fit,code=one_fit(f,args.root/str(f),args.reference/str(f),config,errors)
        scripts.add(code)
        results.extend(rows_fit)
        print(f,'replay 512, new trajectories',len(rows_fit),'cumulative discrepancies',len(errors),flush=True)
    assert len(scripts)==1
    if errors:
        print(json.dumps(errors[:4]))
        if args.out:
            args.out.mkdir(parents=True,exist_ok=True)
            (args.out/'discrepancies.json').write_text(json.dumps(errors,indent=2),encoding='utf8')
        raise SystemExit('Inspect discrepancies before calculating effects.')
    if args.check_fit:
        return
    stats=aggregate(results)
    stats.update(replay_controls=2048,prefix_discrepancies=0)
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'episodes.csv').open('w',encoding='utf8',newline='') as stream:
        writer=csv.DictWriter(stream,list(results[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    (args.out/'effects.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8')
    print(stats['diagnostics'])
    print(stats['effects'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for opt in ('inputs','reference','root'):
        parser.add_argument('--'+opt,type=Path,required=True)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--check-fit',type=int,choices=FITS)
    options=parser.parse_args()
    if not __debug__:
        parser.error('Run with assertions enabled.')
    if not options.check_fit and not options.out:
        parser.error('--out required for the full comparison')
    main(options)
