"""A's registered contrasts and witness decompositions; offline, no inference or world replay."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

from E_first_divergence import classify, compact, fingerprint

N=('projected','N_paired'); ES=('projected','ES_paired'); FIX=('projected','fixed')
TW=('projected','type_witness'); NW=('projected','N_witness'); PW=('persistent_soft','N_witness')
COMPS=(('ES_minus_fixed',ES,FIX),('ES_minus_N',ES,N),
       ('type_witness_minus_persistent_witness',TW,PW),('type_witness_minus_ordinary_witness',TW,NW),
       ('ordinary_witness_minus_persistent_witness',NW,PW))
VALID=set(a for _,l,r in COMPS for a in (l,r))
SAME='different_action_with_matching_recorded_requests_ages_masks_hits_and_draws'

def read(p):return json.loads(p.read_text('utf8'))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('formal',type=Path);ap.add_argument('lock',type=Path)
    ap.add_argument('verified',type=Path);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--ledger',type=Path,required=True);v=ap.parse_args()
    lock=read(v.lock);done=read(v.formal/'complete.json');verified=read(v.verified)
    assert lock['snapshots']==[16,64] and lock['fits']==[41101001,41101002] and len(lock['fixed_proposal_slots'])==6
    assert done['acquisition']==13824 and done['evaluation']==61440 and verified['counts']['evaluation']==61440
    doses=lock['snapshots'];sts={x['id']:x for x in lock['streams']}; assert set(sts)=={0,1}
    all_arms={(m,a) for m,aa in lock['arms'].items() for a in aa}; assert VALID<=all_arms
    regs={tuple(r['key']):r for r in verified['evaluation']};assert len(regs)==480
    counts=Counter();cats=defaultdict(lambda:defaultdict(Counter));cells=defaultdict(Counter)
    tmp=v.ledger.with_name(v.ledger.name+'.partial');assert not any(x.exists() for x in (tmp,v.ledger,v.out))
    with gzip.open(tmp,'xt',encoding='utf8') as ledger:
        for fit in lock['fits']:
            bank=defaultdict(dict)
            for path in sorted((v.formal/str(fit)).glob('*.jsonl.gz')):
                with gzip.open(path,'rt',encoding='utf8') as h:
                    for line_no,line in enumerate(h,1):
                        r=json.loads(line); phase=r['phase']; arm=r['initialization'],r['arm']; st=r['stream']; depth=r['snapshot_depth']; ordn=r['ordinal']
                        assert arm in all_arms and r['fit']==fit and r['proposal'] in lock['fixed_proposal_slots'] and st in sts
                        assert r['seed']==sts[st]['acquisition_first' if phase=='acquisition' else 'evaluation_first']+ordn-1
                        if phase=='acquisition':assert depth is None and arm[1]!='fixed' and 1<=ordn<=64
                        else:assert phase=='frozen' and depth in ([0] if arm[1]=='fixed' else doses) and 1<=ordn<=128
                        slot=bank[phase,r['proposal'],st,r['seed'],ordn];tag=arm+(depth,);assert tag not in slot
                        counts[phase]+=1;slot[tag]=None
                        if arm not in VALID:continue
                        r['_source']=[path.relative_to(v.formal).as_posix(),line_no];x=compact(r)
                        if arm==NW: x['graph']=(fingerprint(r['graph_start']),fingerprint(r['graph_end']))
                        slot[tag]=x
            for key,slot in sorted(bank.items()):
                phase,proposal,stream,seed,ordn=key
                expected=({a+(None,) for a in all_arms if a[1]!='fixed'} if phase=='acquisition' else
                          {a+(d,) for a in all_arms for d in ([0] if a[1]=='fixed' else doses)})
                assert set(slot)==expected
                for depth in doses:
                    if phase=='acquisition' and ordn>depth:continue
                    for name,left,right in COMPS:
                        if phase=='acquisition' and right==FIX:continue
                        lt=left+((depth if phase=='frozen' else None),)
                        rt=right+((0 if right==FIX else depth if phase=='frozen' else None),)
                        l,r=slot[lt],slot[rt];category,details=classify(l,r)
                        g=phase,depth,name;key2=(fit,proposal,stream,*g)
                        vals=dict(pairs=1,left_coverage=l['coverage'],right_coverage=r['coverage'],delta_coverage=l['coverage']-r['coverage'],
                                  left_cow=l['cow'],right_cow=r['cow'],delta_cow=l['cow']-r['cow'])
                        cats[g][category].update(vals);cells[key2].update(vals)
                        op=dict(phase=phase,snapshot=depth,fit=fit,proposal=proposal,stream=stream,seed=seed,contrast=name,
                                left_record=l['source'],right_record=r['source'],category=category,
                                delta_coverage=vals['delta_coverage'],delta_cow=vals['delta_cow'])
                        if l['graph'] is not None and r['graph'] is not None:op['numeric_graphs_equal']=l['graph']==r['graph']
                        if details is not None:
                            op['first_action_index_zero_based']=details['first_action_index_zero_based']
                            if category==SAME:op['first_difference_record']=details
                        ledger.write(json.dumps(op,separators=(',',':'),allow_nan=False)+'\n')
    assert counts=={'acquisition':13824,'frozen':61440}
    cells_out=[]; grouped=[]
    for k,c in sorted(cells.items()):
        fit,slot,st,phase,depth,name=k;n=c['pairs'];assert n==(depth if phase=='acquisition' else 128)
        if phase=='frozen':
            _,left,right=next(x for x in COMPS if x[0]==name)
            l=regs[(fit,slot,st,*left,depth)];r=regs[(fit,slot,st,*right,0 if right==FIX else depth)]
            assert c['delta_coverage']==l['coverage']-r['coverage'] and c['delta_cow']==l['cow']-r['cow']
        cells_out.append(dict(key=k,**c))
    for k,vs in sorted(cats.items()):
        phase,depth,name=k;total=Counter();[total.update(x) for x in vs.values()];n=total['pairs']
        assert n==24*(depth if phase=='acquisition' else 128)
        grouped.append(dict(phase=phase,snapshot=depth,contrast=name,totals=total,categories=dict(vs),
                            mean_coverage_delta=total['delta_coverage']/n,mean_cow_delta=total['delta_cow']/n))
    output=dict(complete=True,description='Post hoc classification, no worlds or inference rerun. Every formal trajectory admitted; every frozen cell reconciled to independently reduced counts.',
                physical=counts,acquisition_prefixes='The first 16 acquisition pairs recur in the 64-world prefix. The single immutable frozen result is reused, not a second outcome, at the two snapshots.',
                scope='Only issued starts, requested targets, inferred target ages, achievement histories and paired draw digests are checked. First-difference classifications do not identify a numerical or simulator cause.',
                paired_ledger=v.ledger.name,results=grouped,cell_reconciliation=cells_out)
    with v.out.open('x',encoding='utf8') as h:json.dump(output,h,indent=2,allow_nan=False)
    tmp.rename(v.ledger)
    for q in grouped:
        if q['phase']=='frozen':print(q['snapshot'],q['contrast'],q['totals']['pairs'],q['mean_coverage_delta'],q['categories'].get(SAME,{}).get('pairs',0))

if __name__=='__main__':main()
