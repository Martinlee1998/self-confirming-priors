"""Condition effects on path and compare two training checkpoints pairwise."""
import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import numpy as np
import reduce_cross as cross
from recipe_audit import audit

FITS=tuple(range(42110001,42110005))
STAGES=(4000,20000)


def summaries(root,stage,fingerprints,starts,targets):
    draws=np.array(list(product(range(4),repeat=4)))
    cells=[]; challenges=[]; checks={}
    fit_stats=defaultdict(Counter)
    by_pair=defaultdict(Counter)
    for fit in FITS:
        d=root/str(stage)/str(fit)
        meta=json.loads((d/'contract.json').read_bytes())
        assert meta['training_updates']==stage and meta['width']==32
        assert meta['replay']['exact'] and meta['stream']==0
        assert meta['fit']==fit and tuple(meta['acquisition'])==cross.ACQ and tuple(meta['evaluation'])==cross.TEST
        for row in cross.records(d/'acq_001.jsonl.gz'):
            assert starts.setdefault(row['proposal'],row['graph_start'])==row['graph_start']
        scores,counts,graphs,checks[fit]=cross.reduce_fit(d,fit,fingerprints)
        cells.extend(scores); challenges.extend(counts)
        rows=audit.selected(d,Path('.'),'replication',fit,['ES_paired','G_paired'])
        audit.collect(rows,*targets,fit_stats,by_pair)
        print(stage,fit,checks[fit],flush=True)
    assert len(fingerprints)==384 and len(cells)==64512 and len(challenges)==216
    result=cross.summarize(cells,challenges,graphs,FITS,draws)
    for rule in ('ES','G'):
        x=sum((v for k,v in fit_stats.items() if k[2]==rule),Counter())
        assert x['worlds']==4*9*64*2
        assert x['challenges']==result['challenges'][rule+'_paired']['offers']
        assert x['probe_first']==result['challenges'][rule+'_paired']['credited']
        result.setdefault('direct_requirements',{})[rule]={k:x[k] for k in audit.TOTALS}
    return dict(result,checks=checks),cells,challenges,fit_stats,by_pair


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    if not __debug__:p.error('Run with assertions')
    a.out.mkdir(parents=True,exist_ok=True)
    fingerprints,starts,result={},{},{}
    for stage in STAGES:
        result[stage],cells,counts,stats,pairs=summaries(a.root,stage,fingerprints,starts,audit.requirements())
        cross.save_csv(a.out,f'coverage_{stage}.csv','fit proposal acquisition_bank test_bank map arm coverage steps',cells)
        cross.save_csv(a.out,f'challenges_{stage}.csv','fit proposal acquisition_bank arm offers credited',counts)
        stats={('enriched_'+str(stage),*k[1:]):v for k,v in stats.items()}
        pairs={('enriched_'+str(stage),*k[1:]):v for k,v in pairs.items()}
        audit.write(a.out/f'by_fit_{stage}.csv',('cohort','acq_bank','rule','fit'),audit.TOTALS,stats)
        audit.write(a.out/f'by_pair_{stage}.csv',('cohort','acq_bank','rule','blocker','probe','class'),audit.OUTCOMES,pairs)
    def values(stage):
        paired=result[stage]['contrasts']['G_paired - ES_paired']['by_fit']
        return np.array([paired[fit] for fit in FITS])
    delta=values(20000)-values(4000)
    resamples=np.array(list(product(range(4),repeat=4)))
    ci=np.quantile(delta[resamples].mean(axis=1),[.025,.975])
    result['change']=dict(by_path=dict(zip(FITS,delta.tolist())),delta=float(delta.mean()),fit_ci95=ci.tolist())
    (a.out/'stage_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['change'])


if __name__=='__main__':main()
