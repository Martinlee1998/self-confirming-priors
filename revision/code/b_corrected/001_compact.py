"""Run-level reporting from an independently reproducible B summary; no pooled pseudoreplication."""
import argparse,collections,json
from pathlib import Path

def compact(inp):
    d=json.loads(inp.read_text());pool=collections.defaultdict(list)
    for r in d['groups']:pool[(r['actor'],r['prior'],r['arm'],r['budget'],r['source'],r['target'])].append(r)
    result=[]
    for (actor,prior,arm,k,source,target),grp in sorted(pool.items()):
        grp=sorted(grp,key=lambda x:x['stream']);assert [r['stream']for r in grp]==[0,1,2,3]and all(r['eval_worlds']==64 for r in grp)
        # Correct direction of complete-trajectory necessity, not an assertion that enforcing it helps scheduling.
        desired=(source=='collect_stone');p=[r['source_to_target_probability']for r in grp]
        result.append({'actor':actor,'prior':prior,'arm':arm,'budget':k,'source':source,'target':target,'primary_focal_for_this_prior':(prior=='mean'and not desired)or(prior=='pro2'and desired),'four_streams_p':p,'endpoints_with_desired_activity':sum((x>.5)==desired for x in p),'supporting_pairs':[r.get('paired_forward',0)for r in grp],'reverse_pairs':[r.get('paired_reverse',0)for r in grp],'unpaired_target_worlds':[r.get('target_without_source',0)for r in grp],'frozen_target_hits_per64':[r['eval_target_hits']for r in grp],'mean_over_four_streams_frozen_coverage':sum(r['eval_coverage_mean']for r in grp)/4,'frozen_actual_actions':[r['eval_native_actions']for r in grp],'acquired_worlds_per_fitted_graph':k,'distinct_frozen_maps':64})
    return {'source_summary':inp.name,'stream_tuples':'four trajectories conditioned on one actor, not four newly fitted neural policies','rows':result}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('summary',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=compact(a.summary)
    with a.out.open('x')as f:json.dump(r,f,indent=2,allow_nan=False);f.write('\n')
    print('summary rows',len(r['rows']))
