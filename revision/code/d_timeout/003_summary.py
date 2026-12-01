"""Prespecified, descriptive summaries of audited graphs; no policy or simulator dependencies."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

def mean(x):return math.fsum(x)/len(x)

def depth_contrast(cell,window):
    # The endpoint is a difference of integer depths summed over 100 paired maps.
    n=cell['arms'][f'N{window}']['evaluation_worlds']
    assert n==cell['arms'][f'DTC{window}']['evaluation_worlds']==100
    raw=cell['contrasts'][str(window)]['delta_frozen_R']
    units=round(raw*5*n)
    assert abs(raw-units/(5*n))<1e-12
    return units/(5*n)
def main():
    arg=argparse.ArgumentParser();arg.add_argument('ledger',type=Path);arg.add_argument('output',type=Path)
    v=arg.parse_args();d=json.loads(v.ledger.read_text());assert d['physical']=={'acq':3840,'eval':9600} and len(d['cells'])==24
    summary=[]
    for pr in ('P2','P1'):
        for L in (100,1000):
            for group in ('all','original4','imitation2'):
                cs=[c for c in d['cells'] if c['prior']==pr and (group=='all' or
                   (c['actor']>1000000000 if group=='original4' else c['actor']<1000000000))]
                ns=[c['arms'][f'N{L}'] for c in cs];ds=[c['arms'][f'DTC{L}'] for c in cs]
                diffs=[depth_contrast(c,L) for c in cs]
                q={'prior':pr,'window':L,'group':group,'graphs':len(cs),'R_DTC_minus_N':mean(diffs),
                   'stream_contrasts':{f"{c['actor']}/{c['stream']}":x for c,x in zip(cs,diffs)},
                   'delta_above_equal_below':[sum(x>0 for x in diffs),diffs.count(0),sum(x<0 for x in diffs)]}
                for n,arms in [('N',ns),('DTC',ds)]:
                    stages=Counter()
                    for a in arms:stages.update(a['acquisition'])
                    q[n]=dict(states=dict(Counter(a['repaired'] for a in arms)),whole_provider_equal_oracle=sum(a['whole_provider_equal_oracle'] for a in arms),
                              R=mean([a['frozen_R'] for a in arms]),acquisition=dict(stages))
                q['excess_total_actions']=q['DTC']['acquisition']['actions']-q['N']['acquisition']['actions']
                summary.append(q)
    with v.output.open('x',encoding='utf8') as h:json.dump({'physical':d['physical'],'actions':d['actions'],'summary':summary},h,indent=2,allow_nan=False)

if __name__=='__main__':main()
