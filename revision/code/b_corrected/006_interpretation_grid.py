"""Complete primary and secondary reporting grids, with fits separate from repeated streams."""
import argparse,json
from pathlib import Path

SETS={'legacy_original_4k':[f'legacy_{s}'for s in (41101001,41101002)],'archived_corpus_20k':[f'archived_{s}'for s in (42110001,42110002)],'first512_enriched_20k':[f'enriched512_{s}'for s in (42110001,42110002)],'full_enriched_20k':[f'enriched_{s}'for s in range(42110001,42110005)],'privileged_script':['script'],'parent_linked_restart_40k':[f'continued_{s}'for s in range(42110001,42110005)]}
PAIRS=(('collect_wood','place_table'),('place_table','make_wood_pickaxe'),('make_wood_pickaxe','collect_stone'),('collect_stone','place_stone'))
GOALS=('collect_wood','place_table','make_wood_pickaxe','collect_stone','place_stone','make_wood_sword','make_iron_sword','eat_cow')
def grid(folder,original_only=False):
    read=lambda n:json.loads((folder/n).read_text())['groups'];b=read('b_results.json');dv=read('dev_results.json');c=read('c_results.json');sets=SETS.copy()
    if original_only:del sets['parent_linked_restart_40k']
    else:b+=read('b40_results.json');dv+=read('dev40_results.json')
    bb={(r['actor'],r['prior'],r['arm'],r['budget'],r['source'],r['target'],r['stream']):r for r in b};dev={(r['actor'],r['stage'],r['target']):r for r in dv};tim={(r['actor'],r['source'],r['target'],r['horizon']):r for r in c};assert len(bb)==len(b)and len(dev)==len(dv)and len(tim)==len(c)
    stages=lambda a:0 if a=='script'else 4000 if a.startswith('legacy_')else 40000 if a.startswith('continued_')else 20000
    development=[];graph=[];timing=[]
    for label,actors in sets.items():
        for g in GOALS:
            ds=[dev[a,stages(a),g]for a in actors];assert all(r['worlds']==64 for r in ds);development.append({'condition':label,'actors':actors,'goal':g,'hits_of_64_at192':[r['hit192']for r in ds],'hits_of_64_at1024':[r['hit1024']for r in ds]})
        if label!='parent_linked_restart_40k':
            for source,target in PAIRS:
                for h in (192,1024):
                    rs=[tim[a,source,target,h]for a in actors];assert all(r['paired_maps']==128 for r in rs);timing.append({'condition':label,'actors':actors,'source':source,'target':target,'horizon':h,**{k:[r[k]for r in rs]for k in ('now_hit','defer_hit','now_only','defer_only','both','neither','now_physical_counterexamples','defer_physical_counterexamples')}})
        priors=('mean','pro2')if label in ('legacy_original_4k','full_enriched_20k','privileged_script')else ('pro2',)
        for prior in priors:
            source,target=('make_iron_sword','eat_cow')if prior=='mean'else ('collect_stone','place_stone')
            for arm in ('N_paired','ES_paired'):
                for k in (16,64):
                    endpoints=[]
                    for a in actors:
                        rs=[bb[a,prior,arm,k,source,target,s]for s in range(4)];start=[bb[a,prior,'initial',0,source,target,s]for s in range(4)];assert all(x['eval_worlds']==64 for x in rs+start)
                        endpoints.append({'actor':a,'p_at_cut':[x['source_to_target_probability']for x in rs],'active_of_four':sum(x['source_to_target_probability']>.5 for x in rs),'forward_worlds':[x.get('paired_forward',0)for x in rs],'reverse_worlds':[x.get('paired_reverse',0)for x in rs],'unpaired_target_worlds':[x.get('target_without_source',0)for x in rs],'focal_hits_of_64_at_K0':[x['eval_target_hits']for x in start],'focal_hits_of_64_at_cut':[x['eval_target_hits']for x in rs],'coverage_change_per_world':[x['eval_coverage_mean']-y['eval_coverage_mean']for x,y in zip(rs,start)]})
                    graph.append({'condition':label,'prior':prior,'source':source,'target':target,'rule':arm,'acquisition_worlds':k,'fits_with_four_repeated_streams':endpoints})
    return {'original_only':original_only,'definition':'Every condition and prespecified horizon retained; actor entries are separate fits or the labeled privileged script. Each four-entry graph vector uses the same policy and 64 held-out maps with four streams. Related 40k children are not new initializations. No pooled significance tests.','direct_requests':development,'focal_graphs':graph,'request_timing':timing}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('results_folder',type=Path);p.add_argument('--original-only',action='store_true');p.add_argument('--out',type=Path,required=True);a=p.parse_args();v=grid(a.results_folder,a.original_only)
    with a.out.open('x')as f:json.dump(v,f,indent=2);f.write('\n')
    print('Retained competence, graph and timing cells:',len(v['direct_requests']),len(v['focal_graphs']),len(v['request_timing']))
