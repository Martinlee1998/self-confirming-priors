"""Exact original-method AST execution with explicitly generalized graph dimension.

Controlled object-method interactions, never a natural-start/neural evaluation.
"""
import ast
import copy
from dataclasses import dataclass, asdict
import itertools
import json
import math
from pathlib import Path
from statistics import fmean
import sys
from typing import Any, Mapping, Sequence
import types

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
BASE = ROOT / 'experiments/alpagd_rl/formal_20260810'
sys.path.insert(0, str(OUT))
from audit_real_priors import fingerprint

def extract(path, names, namespace):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    selected = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert len(selected) == len(names)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)

def original_methods(nodes):
    ns = dict(globals(), TARGETS=tuple(nodes), ARMS=('O','F','U','D'), V11Error=ValueError)
    extract(BASE/'pc3_v11_graph_recovery/run_graph_recovery.py', {'_edge_index','GraphState','TargetProvider'}, ns)
    es = dict(globals(), TARGETS=tuple(nodes), v11=types.SimpleNamespace(**ns),
              PROTOCOL={'pair_memory': {'max_challenges_per_world': 2}})
    extract(BASE/'pc3_v13_evidence_seeking/run_evidence_seeking.py',
            {'_mask_key','_pair_key','_frontier_candidates'}, es)
    return ns, es

def graph(ns, q):
    nodes=ns['TARGETS']; n=len(nodes); alpha=[]; beta=[]
    for a in nodes:
        for b in nodes:
            p=q.get((a,b),.01)
            alpha.append(10*p); beta.append(10*(1-p))
    return ns['GraphState']('U',alpha,beta,[0.]*(n*n),[0.]*(n*n))

def distribution(ns,g,achieved):
    return dict(zip(ns['TARGETS'],ns['TargetProvider'](g,mutable=True).distribution(achieved,0)))

def candidates(es,p,achieved):
    return es['_frontier_candidates'](p,achieved,{},1,set(),set())

def main():
    nodes=json.loads((ROOT/'experiments/alpagd_rl/reference/alpagd_reference_graph_crafter_v1.json').read_text())['nodes']
    ns,es=original_methods(nodes)
    # Invoke the actual v14 parser function, changing only node projection and source list.
    protocol=json.loads((BASE/'pc3_v14_l5_bridge/protocol.json').read_text())
    parser=dict(globals(),NODES=tuple(nodes),PROTOCOL=copy.deepcopy(protocol),_source_root=lambda:ROOT)
    extract(BASE/'pc3_v14_l5_bridge/run_l5_bridge.py',{'_read_completion_q'},parser)
    sources=protocol['source_completions']; qs=[]; retained=[]
    for source in sources:
        parser['PROTOCOL']['source_completions']=[source]
        agg,_=parser['_read_completion_q']()
        q={tuple(k.split('->')):v for k,v in agg.items()}; qs.append(q)
        raw=json.loads((ROOT/source).read_text())
        # All soft edges, not only selected examples, retained under the same >.5 rule.
        retained.append({'source':source,'all_soft_edges':[{'from':e['from_achievement'],'to':e['to_achievement'],
                        'p':e['prior_probability'],'active_blocker':e['prior_probability']>.5}
                        for e in raw['edge_priors'] if e['edge_type']=='soft_facilitator']})
    qs.append({k:fmean(q[k] for q in qs) for k in qs[0]})
    # Explicit diagnostic state intervention: only iron_sword/cow remain unachieved.
    # This isolates a downstream decision effect; it is NOT a naturally reached state claim.
    achieved={a:a not in ('make_iron_sword','eat_cow') for a in nodes}
    rows=[]
    for label,q in zip(['proposal1','proposal2','proposal3','mean3'],qs):
        g=graph(ns,q); p=ns['TargetProvider'](g,mutable=True)
        before=distribution(ns,g,achieved)
        es_candidates=candidates(es,p,achieved)
        index=ns['_edge_index'](nodes.index('make_iron_sword'),nodes.index('eat_cow'))
        sequence=[]
        # These counter updates are ONLY driven by subsequently executed original
        # object methods below, not hand-assigned labels/counter counts.
        for episode in range(1,9):
            hits=execute_source_object_hits()
            earlier=[]
            for hit in hits:
                p.observe_first_hit(hit,tuple(earlier)); earlier.append(hit)
            p.update()
            sequence.append({'controlled_episode':episode,'actual_object_hits':hits,
                             'iron_to_cow_p':g.alpha[index]/(g.alpha[index]+g.beta[index]),
                             'probe_state_distribution':distribution(ns,g,achieved)})
        rows.append({'label':label,'initial_iron_to_cow_p':q[('make_iron_sword','eat_cow')],
                     'diagnostic_mask':achieved,'before':before,'es_candidates':es_candidates,
                     'no_probe_no_new_hits_update': 'No counts change; no timeout-only falsification.',
                     'controlled_source_object_evidence':sequence})
        # Paired three-call horizon: only the soft-edge interpretation changes.
        # Script has fixed per-goal actions. It is not a trained policy.
        typed_q=dict(q); typed_q[('make_iron_sword','eat_cow')]=.01
        rows[-1]['paired_source_method_script']={
            'untyped_probability_projection':run_script(ns,q,achieved),
            'type_aware_ablation':run_script(ns,typed_q,achieved),
            'ablation_scope':'Only iron_sword->cow removed from hard blocking. Not the published method.'}
    synthetic=[]
    cases={
        'parallel_roots': ({}, {'A':False,'B':False,'C':False,'D':False}),
        'fork_branch': ({('A','B'):.9,('A','C'):.9}, {'A':True,'B':False,'C':False,'D':False}),
        'dual_blocker': ({('A','C'):.9,('B','C'):.9}, {'A':False,'B':False,'C':False,'D':True}),
        'single_spurious': ({('B','A'):.9}, {'A':False,'B':False,'C':True,'D':True}),
        'omitted_A_to_B': ({}, {'A':False,'B':False,'C':True,'D':True}),
        'cycle_two': ({('A','B'):.9,('B','A'):.9}, {'A':False,'B':False,'C':True,'D':True})}
    sns,ses=original_methods(('A','B','C','D'))
    for name,(q,mask) in cases.items():
        g=graph(sns,q); p=sns['TargetProvider'](g,mutable=True)
        initial=distribution(sns,g,mask); probes=candidates(ses,p,mask)
        # Synthetic event order, deliberately separate from actual object hits.
        order=['A','B']; p.observe_first_hit('A',()); p.observe_first_hit('B',('A',)); p.update()
        synthetic.append({'case':name,'scope':'synthetic graph and synthetic first-hit order, no environment trajectory',
                          'q':{f'{a}->{b}':v for (a,b),v in q.items()},'mask':mask,'distribution':initial,
                          'es_candidates':probes,'synthetic_hit_order':order,
                          'A_to_B_after_one':g.probability(0,1),'B_to_A_after_one':g.probability(1,0)})
    ref=json.loads((ROOT/'experiments/alpagd_rl/reference/alpagd_reference_graph_crafter_v1.json').read_text())
    v2=json.loads((ROOT/'experiments/alpagd_rl/reference/alpagd_reference_annotation_v2_full_pairs_20260526.json').read_text())
    result={'scope':'generalized exact original v11 provider/v13 candidate methods and original v14 parser; source-object script, NOT neural/native Env.step',
            'source_fingerprints':[fingerprint(str((BASE/p).relative_to(ROOT))) for p in
                ('pc3_v11_graph_recovery/run_graph_recovery.py','pc3_v13_evidence_seeking/run_evidence_seeking.py','pc3_v14_l5_bridge/run_l5_bridge.py')],
            'all_soft_edge_inclusion':retained,'real_proposal_downstream':rows,'synthetic_Q3':synthetic,
            'omission_denominator':{'reference_id':ref['reference_graph_id'],'reference_positive_non_none_pairs':35,
                                   'directed_nonself_universe':22*21,'proposal_count':3,
                                   'zero_omission_claim':'Only relative to v1 35 annotated non-none reference edges, not complete mechanics or all true transitive relations.',
                                   'v2_annotation_mode':v2['annotation_mode'],'v2_rows':len(v2['rows'])}}
    (OUT/'downstream_sensitivity.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'real_rows':len(rows),'synthetic_cases':len(synthetic),'initial_cow_probabilities':{r['label']:r['before']['eat_cow'] for r in rows}}))

def execute_source_object_hits():
    import ruamel.yaml as yaml
    yaml.safe_load=lambda text:yaml.YAML(typ='safe',pure=True).load(text)
    import numpy as np
    package=types.ModuleType('crafter'); package.__path__=[str(ROOT/'external/SEA_dependencies/crafter_footoredo/crafter')]
    sys.modules['crafter']=package
    from crafter import objects
    world=types.SimpleNamespace(random=np.random.RandomState(17),vanila=True,
                                 nearby=lambda pos,distance:(['table','furnace'],None))
    player=objects.Player(world,(0,0)); cow=objects.Cow(world,(0,1))
    # Frozen scripted direct interaction: three unarmed hits then supplied-material recipe.
    # Supplies and nearby are interventions, no navigation or acquisition competence claimed.
    hits=[]
    for _ in range(3): player._do_object(cow)
    if player.achievements['eat_cow']: hits.append('eat_cow')
    for item,count in objects.constants.make['iron_sword']['uses'].items():player.inventory[item]=count
    player._make('iron_sword')
    if player.achievements['make_iron_sword']:hits.append('make_iron_sword')
    assert hits==['eat_cow','make_iron_sword']
    return hits

def run_script(ns,q,initial_mask):
    # Reuse exact package object methods loaded by evidence trials above.
    from crafter import objects
    import numpy as np
    world=types.SimpleNamespace(random=np.random.RandomState(17),vanila=True,
                                 nearby=lambda pos,distance:(['table','furnace'],None))
    player=objects.Player(world,(0,0)); cow=objects.Cow(world,(0,1))
    mask=dict(initial_mask)
    # The mask is an explicit public-history intervention, not a reconstructed
    # naturally reached history. Only new cow/iron hits come from source methods.
    p=ns['TargetProvider'](graph(ns,q),mutable=False)
    target=p.select(mask,0,0.0); trace=[]
    for step in range(1,4):
        if target=='eat_cow':player._do_object(cow)
        elif target=='make_iron_sword':player._make('iron_sword')
        else:raise AssertionError(target)
        new_hits=[a for a in ('eat_cow','make_iron_sword') if not mask[a] and player.achievements[a]]
        trace.append({'call':step,'selected_target':target,'cow_health':cow.health,'new_hits':new_hits})
        for hit in new_hits:mask[hit]=True
        if target in new_hits:target=p.select(mask,0,0.0)
        if target is None:break
    return {'evidence_level':'controlled source-object script with empty resource inventory and intervened history mask; nearby table/furnace supplied',
            'horizon_source_method_calls':3,'trace':trace,'cow_hit':bool(player.achievements['eat_cow'])}

if __name__=='__main__':main()
