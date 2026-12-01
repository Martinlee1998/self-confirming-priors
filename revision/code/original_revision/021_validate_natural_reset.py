"""Check complete unfiltered pairing and report observable event-order coverage."""
import hashlib
import json
from pathlib import Path

OUT=Path(__file__).resolve().parent
def main():
    rows=[json.loads(s) for s in (OUT/'natural_reset_rows.jsonl').read_text().splitlines()]
    assert len(rows)==256
    assert len({(r['proposal'],r['seed']) for r in rows})==256
    details=[]
    for proposal in ('proposal1','proposal2','proposal3','mean3'):
        group=[r for r in rows if r['proposal']==proposal]
        assert sorted(r['seed'] for r in group)==list(range(1660001,1660065))
        event_counts={}
        for arm in ('numeric','iron_soft_not_blocking'):
            cows=0;irons=0;cow_before=0;iron_before=0;ties=0;selected_no_hit=0
            for r in group:
                a=r['arms'][arm]
                assert a['initial_mask_all_zero']
                assert a['steps']==len(a['trace']) and 0<a['steps']<=128
                assert a['cow_achievement_count']==a['trace'][-1]['cow_count']
                assert a['selections'][0]['step']==0
                cow=[h['step'] for h in a['first_hits'] if h['achievement']=='eat_cow']
                iron=[h['step'] for h in a['first_hits'] if h['achievement']=='make_iron_sword']
                cows+=bool(cow);irons+=bool(iron)
                if cow and iron:
                    cow_before+=cow[0]<iron[0];iron_before+=iron[0]<cow[0];ties+=cow[0]==iron[0]
                selected_no_hit+=a['cow_selections']>0 and not cow
            event_counts[arm]={'cow_hit_worlds':cows,'iron_sword_hit_worlds':irons,
                               'cow_before_iron':cow_before,'iron_before_cow':iron_before,'tied':ties,
                               'cow_selected_but_not_hit':selected_no_hit}
        for r in group:
            a=r['arms']['numeric'];b=r['arms']['iron_soft_not_blocking']
            assert a['initial_rgb_sha256']==b['initial_rgb_sha256']
            assert a['selections'][0]['uniform']==b['selections'][0]['uniform']
        details.append({'proposal':proposal,'event_coverage':event_counts,
                        'identical_complete_pair_rows':sum(r['arms']['numeric']==r['arms']['iron_soft_not_blocking'] for r in group)})
    files=('natural_reset.py','natural_reset_manifest.json','natural_reset_rows.jsonl','natural_reset_summary.json')
    result={'status':'PASS','matched_pairs':256,'episodes':512,'coverage':details,
            'sha256':{name:hashlib.sha256((OUT/name).read_bytes()).hexdigest() for name in files},
            'limitations':'No iron-sword paired hit implies no counterevidence under original pair-order update. No automatic graph correction was attempted.'}
    (OUT/'natural_reset_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
if __name__=='__main__':main()
