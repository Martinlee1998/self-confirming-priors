"""Independent reduction of historical outcome records; no extraction or model runs."""
import json
import math
import statistics as st
import tarfile
from collections import defaultdict, Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / 'repository_release_20261008/self-confirming-priors/data/raw'
OUT = Path(__file__).with_suffix('.json')
T = 'ABCDE'
T99 = 1.9842169515086827


def records(name):
    with tarfile.open(RAW / (name + '.tar.gz'), 'r:gz') as archive:
        for member in archive:
            if member.isfile() and member.name.endswith('.json'):
                if ('/world_' in member.name and any(x in member.name for x in ('evaluation/', 'acquisition/'))) or member.name.endswith('fixed_contrast_result.json'):
                    yield member.name, json.load(archive.extractfile(member))


def outcome(arm, errors, identity):
    flags = [bool(arm['final_achievements'][t]) for t in T]
    prefix = next((i for i, hit in enumerate(flags) if not hit), 5)
    derived = dict(R=prefix / 5, Q=sum(flags) / 5, D=int(flags[3]), E=int(flags[4]), full=int(all(flags)))
    for key in ('R', 'Q', 'E_hit', 'full_chain', 'canonical_prefix_depth'):
        expected = derived.get(key, {'E_hit': derived['E'], 'full_chain': derived['full'], 'canonical_prefix_depth': prefix}.get(key))
        if key in arm and abs(float(arm[key]) - expected) > 1e-12:
            errors.append([identity, key, arm[key], expected])
    if any(flags[prefix:]):
        errors.append([identity, 'nonprefix_final_achievements', flags])
    hits = arm.get('first_hit_steps', {})
    for i, t in enumerate(T):
        if (hits.get(t) is not None) != flags[i]:
            errors.append([identity, 'first_hit_vs_final', t])
    if 'native_return' in arm:
        derived['native_return'] = arm['native_return']
    return derived


def contrast(rows, left, right):
    by_world, by_controller, by_run = defaultdict(list), defaultdict(list), defaultdict(list)
    native = []
    for identity, arms in rows:
        c, s, w = identity
        d = arms[left]['R'] - arms[right]['R']
        by_world[w].append(d); by_controller[c].append(d); by_run[(c, s)].append(d)
        if 'native_return' in arms[left] and 'native_return' in arms[right]:
            native.append(arms[left]['native_return'] - arms[right]['native_return'])
    world_effects = [st.mean(ds) for ds in by_world.values()]
    estimate = st.mean(world_effects)
    half = T99 * st.stdev(world_effects) / math.sqrt(len(world_effects))
    return {'direction': left + '-' + right, 'mean_R': estimate, 'world_t95': [estimate-half, estimate+half],
            'worlds': len(world_effects), 'paired_rows': len(rows), 'runs_per_world': sorted(set(map(len, by_world.values()))),
            'controller_effects': {str(c): st.mean(ds) for c, ds in by_controller.items()},
            'run_effects': {f'{c}/{s}': st.mean(ds) for (c,s), ds in by_run.items()},
            'positive_zero_negative_worlds': [sum(d>1e-12 for d in world_effects), sum(abs(d)<=1e-12 for d in world_effects), sum(d< -1e-12 for d in world_effects)],
            'mean_native_return_difference': st.mean(native) if native else None}


def main():
    errors, groups, acquired = [], defaultdict(list), defaultdict(list)
    equality = Counter(); inequality = Counter(); unequal_fields = Counter(); checked = 0
    for dataset in ('study1','study2','study3','study4','study5','baseline_selectors','baseline_sea'):
        for path, source in records(dataset):
            if dataset == 'study1':
                rows = [(tuple((r['controller_seed'],r['stream'],r['world_seed'])), r) for r in source['paired_rows']]
                group = dataset
            else:
                identity = tuple(source['identity'][-3:])
                if dataset in ('study2','study4','baseline_selectors','baseline_sea'):
                    prior = path.split('/')[0].replace('_full','').upper()
                    group = dataset + '/' + prior
                else: group = dataset
                rows = [(identity, source)]
            for identity, row in rows:
                arms = {a: outcome(v, errors, [dataset,path,a]) for a,v in row['arms'].items()}
                checked += len(arms)
                if 'acquisition/' in path:
                    acquired[group].append((identity,row)); continue
                groups[group].append((identity, arms))
                equal_pairs = [('E','O'),('N','F')] if dataset == 'study3' else [(a,'O') for a in ('L5_0','L5_N','L5_ES')] if dataset == 'study5' else []
                for a,b in equal_pairs:
                    key = dataset + '/' + a + '=' + b
                    if row['arms'][a] == row['arms'][b]: equality[key] += 1
                    else:
                        inequality[key] += 1
                        for field in set(row['arms'][a]) | set(row['arms'][b]):
                            if row['arms'][a].get(field) != row['arms'][b].get(field):
                                unequal_fields[key + '/' + field] += 1
    results = {}
    for group, rows in groups.items():
        identities = [i for i,_ in rows]
        assert len(rows)==800 and len(set(identities))==800, (group,len(rows))
        arm_names = list(rows[0][1]); summary = {}
        for a in arm_names:
            summary[a] = {'mean_R':st.mean(v[a]['R'] for _,v in rows),
                          'D_hits':sum(v[a]['D'] for _,v in rows), 'E_hits':sum(v[a]['E'] for _,v in rows),
                          'full_hits':sum(v[a]['full'] for _,v in rows),
                          'mean_native_return': st.mean(v[a]['native_return'] for _,v in rows) if 'native_return' in rows[0][1][a] else None}
        pairs = [('U','F'),('U','D'),('O','F')] if group.startswith('study2/') else [('E','N'),('O','F')] if group=='study3' else [('ES','N'),('N','F'),('ES','F')] if group.startswith('study4/') else [(a,'O') for a in ('L5_0','L5_N','L5_ES')] if group=='study5' else [(a,'N') for a in ('R','UQ','ES')] if group.startswith('baseline_selectors/') else []
        if group=='study1':
            pairs=[('Correct',a) for a in ('P1','P2','P3','P4')]
            for _,arms in rows: arms['mean_swaps']={'R':st.mean(arms[a]['R'] for a in ('P1','P2','P3','P4'))}
            pairs.append(('Correct','mean_swaps'))
        if group.startswith('baseline_sea/'):
            base=dict(groups['study4/'+group.split('/')[1]])
            rows=[(i,dict(a,N=base[i]['N'])) for i,a in rows]; pairs=[('N','SEA-A')]
        results[group]={'arms':summary,'contrasts':[contrast(rows,a,b) for a,b in pairs]}
    repair = {}
    for group, rows in acquired.items():
        if group not in ('study2/P1','study2/P2','study3','study4/P1','study4/P2'):continue
        b,t=(0,1) if group.endswith('/P1') else (1,2)
        chains=defaultdict(list)
        for identity,row in rows: chains[identity[:2]].append((identity[2],row))
        panel=[]
        for identity,chain in sorted(chains.items()):
            chain.sort();assert len(chain)==40
            result={}
            for arm,graph in chain[-1][1]['graphs_after'].items():
                if arm=='D':continue
                alpha,beta=graph['alpha'],graph['beta'];ip=b*5+t;ir=t*5+b
                pos=alpha[ip]/(alpha[ip]+beta[ip]);neg=alpha[ir]/(alpha[ir]+beta[ir])
                hits=sum(r['arms'][arm]['first_hit_steps'][T[b]] is not None and r['arms'][arm]['first_hit_steps'][T[t]] is not None and r['arms'][arm]['first_hit_steps'][T[b]] < r['arms'][arm]['first_hit_steps'][T[t]] for _,r in chain)
                result[arm]={'strict_forward_pair_worlds':hits,'positive_probability':pos,'reverse_probability':neg,'full':pos>.5 and neg<=.5,'partial':pos<=.5 and neg<=.5}
            panel.append({'controller_stream':identity,'arms':result})
        repair[group]=panel
    output={'raw_records_source':str(RAW),'method':'Independent in-memory reduction from raw tar JSON, no existing analyzer imported, no checksum sweep, no extraction',
            'arm_outcomes_reconstructed':checked,'metric_or_first_hit_mismatches':errors,
            'historical_panels':results,'raw_full_field_equal_rows':dict(equality),'raw_full_field_unequal_rows':dict(inequality),
            'unequal_field_counts':dict(unequal_fields),'repair_from_final_counts_and_first_hits':repair}
    OUT.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'output':str(OUT),'arm_outcomes':checked,'metric_errors':len(errors),'effects':{k:[{'direction':c['direction'],'mean_R':c['mean_R']} for c in v['contrasts']] for k,v in results.items()}},indent=2))


if __name__=='__main__': main()
