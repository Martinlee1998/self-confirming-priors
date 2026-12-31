"""Separate Study 1 order costs from matched-panel acquisition timing."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile


def study1(archive):
    found = set()
    reach = defaultdict(Counter)
    changed, higher = Counter(), Counter()
    with tarfile.open(archive, 'r:gz') as src:
        worlds = json.load(src.extractfile('fixed_contrast_worlds/fixed_contrast_worlds_100.json'))['worlds']
        assert len(set(worlds)) == 100
        for seed in range(2026081911, 2026081915):
            data = json.load(src.extractfile(f'fixed_contrast_shards/controller_{seed}.json'))
            for row in data['paired_rows']:
                w, s = row['world_seed'], row['stream']
                key = (seed,w,s)
                assert row['controller_seed']==seed and w in worlds and s in (0,1)
                assert row['common_action_uniform']['identity']==list(key) and key not in found
                found.add(key)
                for label, arm in row['arms'].items():
                    hits = [g for g in 'ABCDE' if arm['first_hit_steps'][g] is not None]
                    assert hits==list('ABCDE'[:len(hits)]) and arm['R']==len(hits)/5
                    if label=='P4':
                        assert arm['first_hit_steps']['C']==row['arms']['Correct']['first_hit_steps']['C']
                    reach[label].update(hits)
                    higher[label] += arm['R'] > row['arms']['Correct']['R']
                    changed[label] += arm['R'] != row['arms']['Correct']['R']
    assert len(found)==800
    return {k:dict(first_hits=dict(reach[k]), changed_R=changed[k], lower_R=changed[k]-higher[k], higher_R=higher[k]) for k in sorted(reach)}


def timing(records):
    counts = defaultdict(Counter)
    early_maps=set()
    with ZipFile(records) as src:
        names=src.namelist()
        for fit in range(2026081911,2026081915):
            for stream in (301,302):
                path = f'code/r2/five/results/formal/full/{fit}/P2_{stream}/acq_'
                entries = [json.loads(src.read(name)) for name in names if name.startswith(path) and name.endswith('.json')]
                assert sorted(r['ordinal'] for r in entries)==list(range(1,41))
                for row in entries:
                    assert row['identity'][:3]==['P2',fit,stream]
                    for arm in ('ES','G'):
                        g=row['before'][arm]
                        # The directed edge C -> B is at row 2, column 1.
                        active=g['alpha'][11]>g['beta'][11]
                        early=row['ordinal']<=8
                        if early:
                            assert active
                            early_maps.add(row['identity'][3])
                        if not active:continue
                        trial=row['arms'][arm]
                        first=trial['decisions'][0]
                        prefix=any(d[1]=='10000' for d in trial['decisions'])
                        if early:
                            assert prefix==(len(trial['decisions'])>=2)
                            if prefix:assert trial['decisions'][1][1]=='10000'
                        focal=[c for c in trial['challenges'] if c['pair']==['B','C']]
                        assert len(focal)<=1 and first[1]=='00000'
                        hits=trial['first_hit_steps']
                        order=hits['B'] is not None and hits['C'] is not None and hits['B']<hits['C']
                        for subset in ['active','first8'] if early else ['active']:
                            c=counts[arm+'_'+subset]
                            c.update(worlds=1, query_after_table=int(prefix), first_C_no_second=int(first[2]=='C' and len(trial['decisions'])==1), focal=len(focal),
                                     ordered=int(order), credited=int(bool(focal) and order))
                            c['first_'+first[2]]+=1
                            c['first_'+first[2]+'_then_prefix']+=int(prefix)
    return dict(counts, early_distinct_maps=len(early_maps))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('study1', type=Path, help='data/raw/study1.tar.gz')
    p.add_argument('matched', type=Path, help='Five_target_records.zip')
    args=p.parse_args()
    print(json.dumps(dict(study1=study1(args.study1), matched_P2=timing(args.matched)),indent=2))
