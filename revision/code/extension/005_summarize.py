"""Independent end-of-bank census; also reconstruct acquisition from actual hits."""
from collections import Counter
from itertools import permutations
import json
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parent
T='ABCDE'; A=('N','E','G','F','GF')
CONTRAST=[('E','N'),('GF','N'),('GF','E'),('G','E'),('F','E'),('GF','G'),('GF','F')]

def read(path):return json.loads(path.read_text())
def classify(g, bad, good):
    off=g['alpha'][bad]<=g['beta'][bad]; on=g['alpha'][good]>g['beta'][good]
    return ('none','partial','full')[int(off)+int(on)]
def census(folder):
    p,c,s=folder.name.split('_');c=int(c);s=int(s)
    first=(27000001 if p=='P1' else 27100001)+(s-181)*1000
    assert read(folder/'done.json')=={'acq':40,'eval':100}
    certification=read(folder/'freeze.json')
    rights='AB' if p=='P1' else 'BC'
    x,y=map(T.index,rights); good,bad=5*x+y,5*y+x
    ac={a:Counter() for a in A}; first_neutral=dict.fromkeys(A); first_full=dict.fromkeys(A)
    prev=None;init=None;trajectory=[];missing=[]
    for w in range(first,first+40):
        r=read(folder/f'acq_{w}.json');before=r['before'];after=r['after']
        if init is None:init=before
        if prev is not None:assert before==prev
        prev=after
        if not r['eligible']:
            assert before==after and not r['arms'];missing.append(['acq',w,r['reason']]);continue
        for a in A:
            ar=r['arms'][a];h=ar['first_hit_steps'];g=after[a]
            f0=before[a];count=ac[a]
            for i,j in permutations(range(5),2):
                ii=5*i+j;v,u=h[T[i]],h[T[j]]
                obs=v is not None and u is not None
                assert g['alpha'][ii]==f0['alpha'][ii]+int(obs and v<u)
                assert g['beta'][ii]==f0['beta'][ii]+int(obs and u<v)
            for kind,yes in [('pair_good',h[T[x]] is not None and h[T[y]] is not None and h[T[x]]<h[T[y]]),
                             ('pair_reverse',h[T[x]] is not None and h[T[y]] is not None and h[T[y]]<h[T[x]])]:
                count[kind]+=int(yes)
            count['actual_actions']+=sum(ar['target_action_counts'].values())
            count['challenges']+=len(ar['es_challenges'])
            count['focal_challenges']+=sum(set(ch['pair'])==set(rights) for ch in ar['es_challenges'])
            count['neutral_follow']+=sum(bool(ch.get('neutral_follow')) for ch in ar['es_challenges'])
            count['focal_neutral_follow']+=sum(bool(ch.get('neutral_follow')) and set(ch['pair'])==set(rights) for ch in ar['es_challenges'])
            count['shadow_opportunities']+=sum(len(d['neutral_options']) for d in ar['decisions'])
            for d in ar['decisions']:
                label='gate_suppressed' if d['ordinary_gate'] else 'ungated'
                count['shadow_'+label]+=len(d['neutral_options'])
                count['focal_shadow_'+label]+=sum(k=='|'.join(sorted(rights)) for k in d['neutral_options'])
            for ch in (ch for ch in ar['es_challenges'] if ch.get('neutral_follow')):
                u,v=(h[e] for e in ch['pair'])
                if u is None and v is None:outcome='neither'
                elif u is None:outcome='blocker_only'
                elif v is None:outcome='target_only'
                else:outcome='ordered' if u<v else 'reverse' if u>v else 'tie'
                count['follow_world_'+outcome]+=1
                if set(ch['pair'])==set(rights):count['focal_follow_world_'+outcome]+=1
            count['worlds_no_second_selection']+=int(a!='N' and len(ar['decisions'])<2)
            if g['alpha'][good]==g['beta'][good] and g['alpha'][bad]==g['beta'][bad] and first_neutral[a] is None:first_neutral[a]=w-first+1
            if classify(g,bad,good)=='full' and first_full[a] is None:first_full[a]=w-first+1
        trajectory.append({a:classify(after[a],bad,good) for a in A})
    assert certification['graphs']==prev
    vals={a:[] for a in A};drift=Counter()
    for w in range(first+100,first+200):
        r=read(folder/f'eval_{w}.json');assert r['before']==r['after']==prev
        if not r['eligible']:
            assert not r['arms'];missing.append(['eval',w,r['reason']]);continue
        for a in A:
            v=r['arms'][a];assert not v['es_challenges'] and v['optimizer_steps']==0
            vals[a].append(v['R'])
        for u,v in permutations(A,2):
            if A.index(u)>=A.index(v) or certification['signatures'][u]!=certification['signatures'][v]:continue
            drift['equal_signature_pairs']+=1
            ar,br=r['arms'][u],r['arms'][v]
            drift['R_diff']+=int(ar['R']!=br['R'])
            drift['different_first_hits']+=int(ar['first_hit_steps']!=br['first_hit_steps'])
    arms={}
    for a in A:
        g=prev[a]; ig=init[a]
        collateral=[T[i]+T[j] for i,j in permutations(range(5),2) if 5*i+j not in (good,bad)
                    and (g['alpha'][5*i+j]>g['beta'][5*i+j])!=(ig['alpha'][5*i+j]>ig['beta'][5*i+j])]
        status=classify(g,bad,good)
        assert status==certification['repair'][a]['status']
        arms[a]=dict(eligible_eval=len(vals[a]),mean_R=mean(vals[a]),frozen_repair=status,
            edges=certification['repair'][a]['edges'],first_world_both_neutral=first_neutral[a],first_world_full=first_full[a],
            final_not_full_after_full=first_full[a] is not None and status!='full',
            acquisition=dict(ac[a]),collateral=collateral)
    contrasts={u+'-'+v:mean([l-r for l,r in zip(vals[u],vals[v])]) for u,v in CONTRAST}
    contrasts['interaction']=(contrasts['GF-G']-contrasts['F-E'])
    return dict(prior=p,controller=c,stream=s,arms=arms,contrasts=contrasts,
                missing=missing,frozen_equal_signature_drift=dict(drift),trajectory=trajectory)

def summarize(rows):
    return {'n_chains':len(rows),'eligible_holdouts':sum(r['arms']['N']['eligible_eval'] for r in rows),
            'R':{a:mean(r['arms'][a]['mean_R'] for r in rows) for a in A},
            'repair':{a:dict(Counter(r['arms'][a]['frozen_repair'] for r in rows)) for a in A},
            'contrast':{k:mean(r['contrasts'][k] for r in rows) for k in rows[0]['contrasts']},
            'acquisition':{a:dict(sum((Counter(r['arms'][a]['acquisition']) for r in rows),Counter())) for a in A}}
if __name__=='__main__':
    paths=sorted((ROOT/'formal').glob('*/done.json'))
    assert len(paths)==32
    rows=[census(path.parent) for path in paths]
    stats={p:{'overall':summarize([r for r in rows if r['prior']==p]),
              'per_controller':{str(c):summarize([r for r in rows if r['prior']==p and r['controller']==c])
                                for c in sorted(set(r['controller'] for r in rows))}} for p in ('P1','P2')}
    (ROOT/'results.json').write_text(json.dumps(dict(stats=stats,chains=rows),allow_nan=False))
    print('Verified 32 chains, 5 arms, 40 acquisition + 100 planned evaluations per chain.')
