"""All planned outcomes and paired contrasts, stratified by source controller."""
from collections import Counter
import json
from pathlib import Path
from statistics import fmean

HERE=Path(__file__).resolve().parent
RAW=HERE/'raw'
CONTROLLERS=[2026081911,2026081912]
LABELS=['source','ABCDE','BACDE']
WORLDS=list(range(21100001,21100017))
rows=[];groups=[];contrasts=[];errors=[]
for controller in CONTROLLERS:
    cohort={}
    for label in LABELS:
        cohort[label]={}
        for world in WORLDS:
            path=RAW/'evaluation'/str(controller)/label/f'world_{world}.json'
            if not path.exists():errors.append(str(path));continue
            r=json.loads(path.read_text())
            assert (r['controller'],r['label'],r['world'])==(controller,label,world)
            assert set(r['arms'])=={'O','N','ES'} and r['device']=='cuda'
            cohort[label][world]=r
            for arm,a in r['arms'].items():
                assert a['optimizer_steps']==0
                if arm!='ES':assert not a['es_challenges']
                rows.append({'controller':controller,'label':label,'world':world,'arm':arm,
                    'R':a['R'],'Q':a['Q'],'steps':a['step_count'],'stop_reason':a['stop_reason'],
                    'hits':a['first_hit_order'],'first_hit_steps':a['first_hit_steps'],
                    'strict_selected_pairs':a['es_pair_evidence'],'challenges':a['es_challenges'],
                    'decision_movement':a['es_provider_decision_movement']})
        for arm in ['O','N','ES']:
            selected=[r for r in rows if r['controller']==controller and r['label']==label and r['arm']==arm]
            groups.append({'controller':controller,'label':label,'arm':arm,'n':len(selected),
                'mean_R':fmean(r['R'] for r in selected),'mean_Q':fmean(r['Q'] for r in selected),
                'hit_worlds':{t:sum(t in r['hits'] for r in selected) for t in 'ABCDE'},
                'challenge_count':sum(len(r['challenges']) for r in selected),
                'challenge_pair_counts':dict(Counter(c['pair_key'] for r in selected for c in r['challenges'])),
                'strict_pair_evidence_count':sum(sum(r['strict_selected_pairs'].values()) for r in selected),
                'movement_worlds':sum(r['decision_movement'] for r in selected),
                'total_actions':sum(r['steps'] for r in selected),'stop_reasons':dict(Counter(r['stop_reason'] for r in selected))})
    for left,right in [('ABCDE','source'),('BACDE','source'),('BACDE','ABCDE')]:
        for arm in ['O','N','ES']:
            ds=[cohort[left][w]['arms'][arm]['R']-cohort[right][w]['arms'][arm]['R'] for w in WORLDS]
            contrasts.append({'controller':controller,'contrast':left+' minus '+right,'arm':arm,
                'n_matched_worlds':len(ds),'mean_R_difference':fmean(ds),
                'positive_worlds':sum(d>1e-10 for d in ds),'negative_worlds':sum(d< -1e-10 for d in ds),
                'zero_worlds':sum(abs(d)<=1e-10 for d in ds),
                'per_world_differences':dict(zip(map(str,WORLDS),ds))})
assert not errors,errors
assert len(rows)==288 and len(list((RAW/'evaluation').glob('*/*/world_*.json')))==96
training=[]
for c in CONTROLLERS:
    for label in ['ABCDE','BACDE']:
        r=json.loads((RAW/'models'/str(c)/label/'complete.json').read_text())
        assert r['updates']==256 and r['processed_label_positions']==32768
        training.append({'controller':c,'label':label,**r})
teacher={label:json.loads((RAW/f'teacher_{label}_audit.json').read_text()) for label in ['ABCDE','BACDE']}
for label,t in teacher.items():
    assert t['requested_and_executed_steps']==dict.fromkeys('ABCDE',800)
    assert t['terminals']==sum(e['terminal'] for world in t['world_events'] for e in world['events'])
batch=[]
for c in CONTROLLERS:
    for label in LABELS:
        receipt=json.loads((RAW/'evaluation'/str(c)/label/'batch_receipt.json').read_text())
        assert receipt['error'] is None
        batch.append({'controller':c,'label':label,**receipt})
report={'status':'COMPLETE_ALL_PLANNED_ROWS_RETAINED','audit':{'models':6,'worlds_per_model':16,'world_receipts':96,'arm_outcomes':288,
    'missing':[],'all_original_worlds_included':True,'all_batch_workers_error_free':True,
    'last_two_numeric_worlds_all_models_present':all((RAW/'evaluation'/str(c)/label/f'world_{w}.json').exists() for c in CONTROLLERS for label in LABELS for w in WORLDS[-2:]),
    'trained_controller_source_count':2,'new_from_scratch_controller_count':0},
    'groups':groups,'paired_contrasts':contrasts,'all_arm_outcomes':rows,'training':training,'teacher_audits':teacher,'batch_costs':batch,
    'limitations':['Only two historical pretrained source controllers; finetuning does not erase canonical history.',
        'Teacher higher-skill exposure has almost no successful higher-target demonstrations.',
        'Cached source-policy recurrent start states approximate updated-policy full-prefix replay.',
        'N/ES graphs restart per world; this is not a persistent40-world acquisition/frozen-graph repair trial.',
        'Six model variants and288 arm outcomes are not six or288 independent controller training seeds.',
        'All contrasts are descriptive conditional on these source mothers and the16 common held-out worlds; no significance or equivalence claim.']}
(HERE/'complete_report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'audit':report['audit'],'groups':groups,'paired_contrasts':[{k:v for k,v in r.items() if k!='per_world_differences'} for r in contrasts]},indent=2))
