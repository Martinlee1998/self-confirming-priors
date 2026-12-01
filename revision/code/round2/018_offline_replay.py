"""Independent raw numerical replay. Python standard library only; no simulator/API/training.
Run from any directory after extracting the round2 archive.
"""
import collections
import json
from pathlib import Path
import runpy

ROUND = Path(__file__).resolve().parents[1]
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def lines(p): return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
def main():
    c=ROUND/'compute'; panel=c/'selector22_formal'
    targets=read(c/'corpus/protocol.lock')['targets']; idx={n:i for i,n in enumerate(targets)}
    a=lines(panel/'acquisition.jsonl'); b=lines(panel/'evaluation.jsonl'); f=lines(panel/'frozen_graphs.jsonl')
    assert (len(a),len(b),len(f))==(320,480,20)
    groups=collections.defaultdict(list); keys=set(); resets={}
    for phase,rows in [('acquisition',a),('frozen',b)]:
        for r in rows:
            key=(r['fit'],r['stream'],r['arm'],phase,r['seed']); assert key not in keys; keys.add(key)
            assert resets.setdefault(r['seed'],r['reset_state_sha256'])==r['reset_state_sha256']
            assert len(r['actions'])==r['native_steps']<=1024 and r['coverage']==len(r['first_hit_steps'])
            assert all(0<=x<17 for x in r['actions'])
            if phase=='frozen': assert r['graph_start']==r['graph_end'] and not r['paired_commits'] and not r['witnesses']
            else:
                alpha=list(r['graph_start']['alpha']); beta=list(r['graph_start']['beta']); hits=r['first_hit_steps']
                for x,sx in hits.items():
                    for y,sy in hits.items():
                        if sx<sy: alpha[idx[x]*22+idx[y]]+=1; beta[idx[y]*22+idx[x]]+=1
                for w in r['witnesses']:
                    x,y=w['edge']; assert y in hits and x not in hits
                    beta[idx[x]*22+idx[y]]+=w['beta_added']
                assert alpha==r['graph_end']['alpha'] and beta==r['graph_end']['beta']
            groups[(r['fit'],r['stream'],r['arm'],phase)].append(r)
    published=read(panel/'audit_summary.json')
    for chain in published['chains']:
        for phase in ('acquisition','frozen'):
            rows=groups[chain['fit'],chain['stream'],chain['arm'],phase]; hits=[r['first_hit_steps'] for r in rows]
            vals=dict(n=len(rows),cow_hits=sum('eat_cow' in h for h in hits),sword_hits=sum('make_iron_sword' in h for h in hits),native_steps=sum(r['native_steps'] for r in rows),mean_distinct_achievements=sum(len(h) for h in hits)/len(rows),cow_without_sword=sum('eat_cow' in h and 'make_iron_sword' not in h for h in hits),strict_cow_before_sword=sum('eat_cow' in h and 'make_iron_sword' in h and h['eat_cow']<h['make_iron_sword'] for h in hits),achievements_by_goal={t:sum(t in h for h in hits) for t in targets})
            for k,v in vals.items(): assert v==chain[phase][k],(k,v)
    individual=0
    for folder in sorted((c/'individual_frozen').glob('fit_*')):
        summary=read(folder/'summary.json')
        for path in sorted(folder.glob('proposal_*.jsonl')):
            rows=lines(path); assert len(rows)==48; individual+=len(rows)
            proposal=int(path.stem.split('_')[1])
            for control,rr in [('raw',rows[:24]),('focal_nonblocking',rows[24:])]:
                s=next(x for x in summary['rows'] if x['proposal']==proposal and x['control']==control)
                assert s['cow_hits']==sum('eat_cow' in r['first_hit_steps'] for r in rr)
                assert s['native_steps']==sum(len(r['actions']) for r in rr)
                assert s['mean_coverage']==sum(len(r['first_hit_steps']) for r in rr)/24
                for r in rr: assert r['graph_start']==r['graph_end'] and not r['witnesses'] and not r['paired_commits']
    assert individual==288
    dev=0
    for folder in sorted(c.glob('controller_*')):
        rows=read(folder/'forced.json')['rows']; assert len(rows)==64; dev+=len(rows)
        for r in rows: assert r['steps']==len(r['trace'])
    corpus=read(c/'corpus/summary.json')['rows']; assert len(corpus)==512 and len({r['seed'] for r in corpus})==512
    assert len(list((c/'corpus').glob('*.npz')))==511
    # This original summarizer recomputes all 1024 native-start rows, receipts and paired summaries.
    start=ROUND/'director/start_results.json'; before=read(start)
    runpy.run_path(str(ROUND/'director/summarize_starts.py'),run_name='__main__')
    assert before==read(start)
    result=dict(passed=True,mean_raw_rows=800,graph_alpha_beta_replayed=True,mean_aggregate_groups=40,individual_rows=individual,development_rows=dev,corpus_reports=512,corpus_npz=511,native_start_rows=before['actual_policy_executions'],limitations=['No simulator action replay or retraining performed','NPZ tensor validation requires NumPy; checkpoint load requires PyTorch','API interpretation and historical B7/multiblocker audit run separately with extension evidence extracted'])
    print(json.dumps(result,indent=2)); return result
if __name__=='__main__': main()
