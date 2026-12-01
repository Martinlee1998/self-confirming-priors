"""Independent raw reduction of direct DTC, fixed uniform and new-stream ES panels."""
import json
import statistics as st
import tarfile
from collections import defaultdict, Counter
from pathlib import Path
from historical_raw import ROOT, outcome

BASE=ROOT/'revision_neucom_20261117/experiments'
OUT=Path(__file__).with_suffix('.json')

def rows(source):
    if source.is_dir():
        for path in source.rglob('world_*.json'):
            yield str(path),json.loads(path.read_text(encoding='utf-8'))
    else:
        with tarfile.open(source,'r:gz') as archive:
            for member in archive:
                if member.isfile() and '/world_' in member.name and member.name.endswith('.json'):
                    yield member.name,json.load(archive.extractfile(member))

def main():
    sources={'dtc1000':BASE/'dtc/r2_evidence.tar.gz',
             'dtc100':BASE/'dtc/r3_complete_evidence/output',
             'uniform':BASE/'dtc/snu_complete_evidence.tar.gz',
             'es_streams':BASE/'es_seeds/r2_cpu/es_seeds_final_raw_evidence.tar.gz'}
    errors=[];results={}
    for panel,source in sources.items():
        cells=defaultdict(lambda:defaultdict(dict));acquisition=defaultdict(list);counts=Counter();excluded=[];uniform_count=0;uniform_errors=[]
        for path,row in rows(source):
            prior,seed,stream=row['identity'][:3]
            world=row['world'] if panel=='es_streams' else row['identity'][3]
            phase='evaluation' if row['phase'] in ('evaluate','evaluation') or '/evaluation/' in path.replace('\\','/') else 'acquisition'
            if not row.get('arms'):
                excluded.append({'prior':prior,'seed':seed,'stream':stream,'world':world,'classification':row.get('classification'),'arm_steps':row.get('arm_steps')});continue
            counts[prior+'/'+phase]+=1
            for arm,raw in row['arms'].items():
                value=outcome(raw,errors,[panel,path,arm])
                if phase=='evaluation':
                    key=(prior,seed,stream);assert world not in cells[key][arm]
                    cells[key][arm][world]=value
                if panel=='uniform' and arm=='U':
                    for event in raw['selection_events']:
                        allowed=[t for t in 'ABCDE' if raw['first_hit_steps'][t] is None or raw['first_hit_steps'][t]>event['step']]
                        want=[1/len(allowed) if t in allowed else 0 for t in 'ABCDE']
                        if len(event['distribution'])!=5 or any(abs(a-b)>1e-12 for a,b in zip(want,event['distribution'])) or (event['target'] is not None and event['target'] not in allowed):
                            uniform_errors.append([path,event])
                        uniform_count+=1
            if phase=='acquisition':acquisition[(prior,seed,stream)].append((world,row))
        summaries={}
        for prior in ('P1','P2'):
            selected={k:v for k,v in cells.items() if k[0]==prior};arm_names=list(next(iter(selected.values())))
            assert all(len({tuple(sorted(ws)) for ws in arms.values()})==1 for arms in selected.values())
            chain_means={k:{arm:st.mean(v['R'] for v in worldrows.values()) for arm,worldrows in arms.items()} for k,arms in selected.items()}
            means={arm:st.mean(v[arm] for v in chain_means.values()) for arm in arm_names}
            graph_counts=defaultdict(Counter);costs=defaultdict(Counter);chain_counts=[]
            for key in sorted(selected):
                acq=sorted(acquisition[key]);assert len(acq)==40
                last=acq[-1][1]
                graphs={'DTC':last['graph_after'],'N':last['natural_graph_after']} if panel.startswith('dtc') else last['graphs_after']
                b,t=(0,1) if prior=='P1' else (1,2);ip=b*5+t;ir=t*5+b
                for arm,g in graphs.items():
                    if panel=='uniform':continue
                    p=g['alpha'][ip]/(g['alpha'][ip]+g['beta'][ip]);q=g['alpha'][ir]/(g['alpha'][ir]+g['beta'][ir])
                    status='full' if p>.5 and q<=.5 else 'partial' if p>.5 or q<=.5 else 'none'
                    graph_counts[arm][status]+=1
                chain_counts.append({'controller':key[1],'stream':key[2],'evaluation_worlds':len(next(iter(selected[key].values()))),'R':chain_means[key]})
                for _,row in acq:
                    for arm,r in row['arms'].items():
                        for field in ('step_count','challenges','challenge_actions'):
                            costs[arm][field]+=r.get(field,0)
            pairs=[('ES','N')] if panel=='es_streams' else [('S','U'),('N','U'),('N','S')] if panel=='uniform' else [('FROZEN_DTC','FROZEN_N')] if panel=='dtc100' else []
            summaries[prior]={'phase_rows':{p:counts[prior+'/'+p] for p in ('acquisition','evaluation')},'equal_run_mean_R':means,
                              'paired_differences':{a+'-'+b:{'equal_run':st.mean(v[a]-v[b] for v in chain_means.values()),
                                  'by_controller':{str(seed):st.mean(v[a]-v[b] for k,v in chain_means.items() if k[1]==seed) for seed in sorted({k[1] for k in selected})}} for a,b in pairs},
                              'graph_status_counts':dict(graph_counts),'acquisition_costs':dict(costs),'chains':chain_counts}
        results[panel]={'source':str(source),'panels':summaries,'excluded_rows':excluded,'uniform_events_checked':uniform_count,'uniform_errors':uniform_errors}
    output={'metric_mismatches':errors,'panels':results,'method':'Raw record reduction; no previous analyzer imported, no checksum sweep or simulation'}
    OUT.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'metric_errors':len(errors),'panels':{p:{k:{x:v[x] for x in ('phase_rows','equal_run_mean_R','paired_differences','graph_status_counts')} for k,v in r['panels'].items()} for p,r in results.items()},'uniform_events':results['uniform']['uniform_events_checked'],'uniform_errors':len(results['uniform']['uniform_errors'])},indent=2))

if __name__=='__main__': main()
