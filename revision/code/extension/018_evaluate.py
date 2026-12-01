"""End-to-end native deployment of every edge from the second-family capture."""
from concurrent.futures import ProcessPoolExecutor
import copy
import json
from pathlib import Path
import sys
import time

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'native_blind'))
from run_native_blind import graph, original_methods, episode

def run(task):
    arm,rule,stream=task
    name=f'{arm}_{rule}_{stream}'
    folder=OUT/'native'/name;folder.mkdir(exist_ok=True,parents=True)
    nodes=json.loads((OUT.parents[2]/'repository_release_20261008/self-confirming-priors/data/llm/context/achievements.json').read_text())['achievement_ids']
    priors=json.loads((OUT/'prior.json').read_text())
    q={(e['source'],e['target']):e['q'] for e in priors}
    assert len(q)==462 and set(q)=={(a,b) for a in nodes for b in nodes if a!=b}
    ns,es=original_methods(nodes);g=graph(ns,q)
    def active():
        return [(i,j) for i,a in enumerate(nodes) for j,b in enumerate(nodes) if i!=j and g.probability(i,j)>.5]
    for stage,n in [('acq',20),('eval',24)]:
        if stage=='eval':
            (folder/'freeze.json').write_text(json.dumps(g.to_json()))
        for k in range(n):
            world=(28000001+1000*stream if stage=='acq' else 28100001)+k
            useed=(28200001+1000*stream if stage=='acq' else 28300001)+k
            path=folder/f'{stage}_{world}.json'
            before=copy.deepcopy(g.to_json())
            if path.exists():
                row=json.loads(path.read_text())
                assert row['world']==world and row['graph_before']==before
                g=ns['GraphState'].from_json(row['graph'])
                continue
            edges=active()
            row=episode(ns,es,g,set(),arm if stage=='acq' else 'N',world,useed,stage=='acq')
            awards={h:tr['step'] for tr in row['trace'] for h in tr['first_hits']}
            contrad=[]
            if stage=='acq':
                for i,j in edges:
                    a,b=nodes[i],nodes[j]
                    if b in awards and row['counts'][a]==0:
                        if rule=='witness':g.beta[i*len(nodes)+j]+=1
                        contrad.append([a,b,awards[b]])
            elif before!=g.to_json() or row['update'] is not None:raise RuntimeError('Frozen graph mutated')
            row.update(world=world,stream=stream,rule=rule,arm=arm,stage=stage,
                       graph_before=before,graph=g.to_json(),censored_witness=contrad)
            temp=path.with_suffix('.tmp');temp.write_text(json.dumps(row,separators=(',',':')));temp.replace(path)
    (folder/'done.json').write_text(json.dumps(dict(acq=20,eval=24)))
    return name

def main():
    tasks=[(a,u,s) for s in range(4) for a in ('N','blind_probe') for u in ('paired','witness')]
    assert len(json.loads((OUT/'prior.json').read_text()))==462
    with ProcessPoolExecutor(max_workers=2) as ex:
        for x in ex.map(run,tasks):print('COMPLETE',x,flush=True)
if __name__=='__main__':main()
