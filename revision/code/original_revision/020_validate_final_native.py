"""Validate fixed native supplement; expose failures and graph side effects."""
import json
from pathlib import Path
OUT=Path(__file__).resolve().parent
def main():
    acquisition=[json.loads(s) for s in (OUT/'final_native_acquisition.jsonl').read_text().splitlines()]
    evaluation=[json.loads(s) for s in (OUT/'final_native_evaluation.jsonl').read_text().splitlines()]
    assert len(acquisition)==64 and len(evaluation)==32
    s=json.loads((OUT/'final_native_summary.json').read_text());groups=[]
    for stream in (0,1):
        for arm in ('X_order_informed','reverse_exposure'):
            rows=[r for r in acquisition if r['stream']==stream and r['arm']==arm]
            assert [r['seed'] for r in rows]==list(range(1662001+1000*stream,1662017+1000*stream))
            assert all(r['steps']==len(r['trace']) and r['steps']<=1024 for r in rows)
            ev=[r['result'] for r in evaluation if r['stream']==stream and r['arm']==arm]
            assert [r['seed'] for r in ev]==list(range(1664001,1664009))
            positive=counter=0;failures=[]
            for r in rows:
                hits={h['achievement']:h['step'] for h in r['first_hits']}
                if 'eat_cow' in hits and 'make_iron_sword' in hits:
                    counter+=hits['eat_cow']<hits['make_iron_sword'];positive+=hits['make_iron_sword']<hits['eat_cow']
                failures.extend({'seed':r['seed'],**g} for g in r['goals'] if not g['success'])
            graph=rows[-1]['graph_after']
            n=int(len(graph['alpha'])**.5)
            active=sum(a/(a+b)>.5 for i,(a,b) in enumerate(zip(graph['alpha'],graph['beta'])) if i//n!=i%n)
            groups.append({'stream':stream,'arm':arm,'actual_counter_pair_worlds':int(counter),'actual_positive_pair_worlds':int(positive),
                           'final_iron_cow_p':rows[-1]['edge_after'],'threshold_crossings':[r['seed'] for r in rows if r['threshold_crossed']],
                           'failures':failures,'active_full_graph_edges':active,
                           'eval_initial_cow_p':ev[0]['initial_cow_probability'],
                           'eval_initial_cow_selected':sum(r['selections'][0]['target']=='eat_cow' for r in ev),
                           'eval_cow_selections':sum(r['cow_selections'] for r in ev),
                           'eval_cow_hit_worlds':sum(r['cow_achievement_count']>0 for r in ev),
                           'eval_steps':sum(r['steps'] for r in ev)})
    for seed in range(1664001,1664009):assert len({r['result']['initial_rgb_sha256'] for r in evaluation if r['result']['seed']==seed})==1
    out={'validation':'PASS','acquisition_episodes':64,'evaluation_episodes':32,
         'native_steps':sum(r['steps'] for r in acquisition)+sum(r['result']['steps'] for r in evaluation),
         'elapsed_seconds':s['elapsed_seconds'],'groups':groups}
    (OUT/'final_native_validation.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
