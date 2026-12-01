"""Five frozen-policy arms; changes are confined to acquisition target selection."""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
OLD = Path('${ORIGINAL_EXPERIMENTS_ROOT}/neucom_revision_20261117_es_seeds_r2_cpu/src')
sys.path.insert(0, str(OLD))
from run_es_seeds_eligibility import load, repair, CONTROLLERS

ARMS = ('N', 'E', 'G', 'F', 'GF')
STREAMS = (181, 182, 183, 184)

def follow(base, provider, mask, hist, world, used_masks, used_pairs):
    keymask = base._mask_key(mask)
    if keymask in used_masks or len(used_pairs) >= base.PROTOCOL['pair_memory']['max_challenges_per_world']:
        return []
    mass = provider.distribution(mask, 0)
    options=[]
    for k, r in sorted(hist.items()):
        a,b=r['pair']; i,j=base.TARGETS.index(a),base.TARGETS.index(b)
        if (k in used_pairs or r.get('attempts',0)==0 or r.get('extra_offers',0)>=3
            or r['cooldown_until_world']>=world or mask[a] or mask[b] or min(mass[i],mass[j])<=0):
            continue
        if provider.graph.probability(i,j)!=0.5 or provider.graph.probability(j,i)!=0.5:
            continue
        options.append(dict(pair=(a,b),pair_key=k,mask=keymask,probe_target=a,blocker=b,
            evidence_edge=[a,b],evidence_edge_probability_before=0.5,
            decision_impact=0.0,neutral_follow=True))
    return options

def instrument(base, arm):
    original=base._select_target
    calls=[]
    def choose(provider, mask, u, mode, hist, world, used_masks, used_pairs):
        first=not calls
        opts=follow(base,provider,mask,hist,world,used_masks,used_pairs)
        ordinary_first=first and arm in ('G','GF')
        if ordinary_first:
            choice=(provider.select(mask,0,u),None,False)
        elif opts and arm in ('F','GF'):
            pick=opts[min(int(u*len(opts)),len(opts)-1)]
            choice=(pick['probe_target'],pick,True)
        else:
            choice=original(provider,mask,u,mode,hist,world,used_masks,used_pairs)
        calls.append({'mask':base._mask_key(mask),'first':first,'ordinary_gate':ordinary_first,
                      'neutral_options':[item['pair_key'] for item in opts],
                      'chosen_pair':choice[1]['pair_key'] if choice[1] else None,
                      'target':choice[0]})
        return choice
    return original,choose,calls

def run_chain(task):
    prior,ctrl,stream,smoke=task
    import torch
    torch.set_num_threads(1)
    base=load(prior)
    from experiments.alpagd_rl.formal_20260810.pc3_long_horizon.handoff import open_arm_handoffs,HandoffError
    from experiments.alpagd_rl.formal_20260810.q0_state_bank.planner import PlannerError
    assert base.TARGET_WINDOW==1000 and base.HORIZON==10000
    folder=ROOT/('smoke_data' if smoke else 'formal')/f'{prior}_{ctrl}_{stream}'
    folder.mkdir(parents=True,exist_ok=True)
    graphs={a:base._initial_corrupt_graph() for a in ARMS}
    history={a:{} for a in ARMS}
    device=torch.device('cpu')
    model=base._final_checkpoint_model(checkpoint=base._checkpoint(ctrl),controller_seed=ctrl,device=device)
    # One fingerprint per process-chain, never per world.
    def file_id(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    provenance={k:file_id(p) for k,p in dict(policy=base._checkpoint(ctrl),historical_runner=base.__file__,extension=__file__,protocol=ROOT/'PROTOCOL.md').items()}
    receipt=folder/'provenance.json'
    if receipt.exists():assert json.loads(receipt.read_text())==provenance
    else:base._atomic_json(provenance,receipt)
    start=(27990001 if smoke else 27000001)+(100000 if prior=='P2' and not smoke else 100 if prior=='P2' else 0)+(stream-181)*1000
    n_acq,n_eval=(2,1) if smoke else (40,100)
    outcomes={}
    for phase,ww in [('acq',range(start,start+n_acq)),('eval',range(start+100,start+100+n_eval))]:
        frozen={a:g.to_json() for a,g in graphs.items()}
        if phase=='eval':
            base._atomic_json({'repair':{a:repair(base,g,prior) for a,g in graphs.items()},
                'graphs':frozen,'history':history,'signatures':{a:base._decision_signature(base.v11.TargetProvider(g,mutable=False)) for a,g in graphs.items()}},folder/'freeze.json')
        for world in ww:
            path=folder/f'{phase}_{world}.json'
            before={a:g.to_json() for a,g in graphs.items()}
            if path.exists():
                row=json.loads(path.read_text())
                assert row['world']==world and row['before']==before and row['identity']==[prior,ctrl,stream,smoke]
                if phase=='acq':
                    history=row['history']
                    graphs={a:base.v11.GraphState.from_json(d) for a,d in row['after'].items()}
                else: assert row['after']==before==frozen
                continue
            t=time.monotonic()
            try:
                prefix,handoffs=open_arm_handoffs(world,ARMS)
            except (PlannerError,HandoffError) as err:
                if not ((isinstance(err,PlannerError) and str(err) in ('terminal_or_horizon','no_reachable_goal')) or
                        (isinstance(err,HandoffError) and str(err)=='PC-3 replay did not reach a live stepped handoff')):raise
                base._atomic_json(dict(identity=[prior,ctrl,stream,smoke],world=world,eligible=False,reason=str(err),
                                      before=before,after=before,history=history,arms={}),path)
                continue
            arms={}
            kind=11 if phase=='acq' else 21
            tu,au=base._uniforms(ctrl,world,stream,kind),base._uniforms(ctrl,world,stream,kind+1)
            try:
                for arm in ARMS:
                    enabled=phase=='acq' and arm!='N'
                    original,choose,calls=instrument(base,arm)
                    if enabled: base._select_target=choose
                    try:
                        result=base._run_arm(model=model,handoff=handoffs[arm],provider=base.v11.TargetProvider(graphs[arm],mutable=phase=='acq'),
                            device=device,target_uniforms=tu,action_uniforms=au,mode='ES' if enabled else 'N',world=world,
                            es_history=history[arm] if enabled else None,selection_mode=None if enabled else 'ordinary')
                    finally: base._select_target=original
                    for ch in result['es_challenges']:
                        if ch.get('neutral_follow'):
                            rec=history[arm][ch['pair_key']]
                            rec['extra_offers']=rec.get('extra_offers',0)+1
                            assert rec['extra_offers']<=3
                    result['decisions']=calls
                    arms[arm]=result
            finally:
                for handoff in handoffs.values():handoff.close()
            after={a:g.to_json() for a,g in graphs.items()}
            assert all(a['optimizer_steps']==0 for a in arms.values())
            if phase=='eval':
                assert before==after==frozen and all(not a['es_challenges'] for a in arms.values())
            base._atomic_json(dict(identity=[prior,ctrl,stream,smoke],world=world,eligible=True,prefix_steps=len(prefix),
                                   before=before,after=after,history=history,arms=arms,wall=time.monotonic()-t),path)
        outcomes[phase]=len(list(folder.glob(phase+'_*.json')))
    base._atomic_json(outcomes,folder/'done.json')
    return [prior,ctrl,stream,outcomes]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true');parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    tasks=[(p,c,s,args.smoke) for s in STREAMS for c in CONTROLLERS for p in ('P1','P2')]
    if args.smoke: tasks=tasks[:2]
    else:
        assert (ROOT/'smoke_pass.json').is_file(), 'complete out-of-bank smoke and selector tests first'
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done in pool.map(run_chain,tasks):print(json.dumps(done),flush=True)
if __name__=='__main__':main()
