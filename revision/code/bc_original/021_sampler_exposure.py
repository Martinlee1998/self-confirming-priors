"""Replay only NumPy chunk indices against recorded action labels. No policy or simulator."""
import argparse,concurrent.futures,json,multiprocessing as mp
from pathlib import Path
import numpy as np

ACTIONS=('noop','move_left','move_right','move_up','move_down','do','sleep','place_stone','place_table','place_furnace','place_plant','make_wood_pickaxe','make_stone_pickaxe','make_iron_pickaxe','make_wood_sword','make_stone_sword','make_iron_sword')
HERE=Path(__file__).resolve().parent;BANKS={};GOALS=()

def bank(folder,scheduled,limit=None):
    reports=sorted(folder.glob('[0-9]*.json'));assert len(reports)==scheduled
    if limit is not None:reports=reports[:limit]
    rows=[];length=[];codes=[];totals=np.zeros((22,17),dtype=np.int64)
    for p in reports:
        meta=json.loads(p.read_text());n=int(meta['steps']);goal=GOALS.index(meta['target']);data=p.with_suffix('.npz')
        if not n:assert not data.exists();continue
        with np.load(data,allow_pickle=False)as z:labels=z['labels']  # Only this named array is materialized.
        assert labels.shape==(n,) and labels.min()>=0 and labels.max()<17;totals[goal]+=np.bincount(labels,minlength=17);rows.append(labels.astype(np.uint8));length.append(n);codes.append(goal)
    ln=np.array(length);start=np.cumsum(np.r_[0,ln[:-1]]);return {'labels':np.concatenate(rows),'starts':start,'lengths':ln,'goals':np.array(codes),'scheduled':len(reports),'available':totals}

def sample(spec):
    kind,seed,phase=spec;bank=BANKS[kind];ln=bank['lengths'];rng=np.random.default_rng(seed+50000000 if phase=='restart'else seed);offset=np.arange(32)[:,None];table=np.zeros(22*17,dtype=np.int64);seen=np.zeros(len(bank['labels']),dtype=bool);result=[]
    cuts=(20000,)if phase=='restart'else (4000,12000,20000)
    for t in range(1,20001):
        ids=rng.integers(len(ln),size=8);begin=np.asarray([rng.integers(ln[j])for j in ids]);ix=bank['starts'][ids][None,:]+(offset+begin[None,:])%ln[ids][None,:]
        seen[ix]=True;code=bank['goals'][ids][None,:]*17+bank['labels'][ix];table+=np.bincount(code.ravel(),minlength=22*17)
        if t in cuts:
            assert int(table.sum())==t*256;result.append({'corpus':kind,'initialization':seed,'phase':phase,'updates_in_this_phase':t,'lifetime_updates':t+20000 if phase=='restart'else t,'sampled_label_positions':t*256,'distinct_source_positions_sampled':int(seen.sum()),'requested_goal_by_demonstrated_action':table.reshape(22,17).tolist()})
    return result

def emit(path,data):
    with path.open('x')as f:json.dump(data,f,indent=2);f.write('\n')

def reconstruct(old,new,out,workers):
    global BANKS,GOALS
    provenance=json.loads((HERE/'initialization_and_teacher_exposure.json').read_text());GOALS=tuple(provenance['corpora']['enriched5888']['by_requested_target']);assert len(GOALS)==22 and len(ACTIONS)==17
    BANKS={'archived':bank(old,512),'enriched512':bank(new,5888,512),'enriched':bank(new,5888)}
    specs=[(k,s,'fresh')for k in ('archived','enriched512','enriched')for s in range(42110001,42110005 if k=='enriched'else 42110003)]+[('enriched',s,'restart')for s in range(42110001,42110005)]
    if workers==1:rows=[sample(s)for s in specs]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('fork'))as pool:rows=list(pool.map(sample,specs))
    measurements=[x for group in rows for x in group];assert len(specs)==12 and len(measurements)==28
    data={'policy_calls':0,'new_teacher_missions':0,'arrays_read':['labels'],'meaning':'Repeated cyclic sampled positions, not unique examples or successful learned actions. Restart counts only the additional phase.','goal_order':GOALS,'action_order':ACTIONS,'all_phases':12,'corpora':{k:{'scheduled_maps':b['scheduled'],'nonempty_maps':len(b['lengths']),'available_positions':len(b['labels']),'available_goal_by_action':b['available'].tolist()}for k,b in BANKS.items()},'stages':measurements};emit(out,data);print('Reconstructed all 12 planned NumPy sequences, 28 retained stage endpoints.')

def verify(raw,root,out,partial):
    data=json.loads(raw.read_text());rows=[]
    for r in data['stages']:
        restart=r['phase']=='restart';actor=('continued'if restart else r['corpus'])+'_'+str(r['initialization']);marker=root/actor/f"stage_{r['lifetime_updates']}.json"
        if not marker.exists() and partial:continue
        saved=json.loads(marker.read_text());counts=saved['additional_positions_by_goal'if restart else 'realized_target_positions'];a=np.asarray(r['requested_goal_by_demonstrated_action'],dtype=np.int64);assert a.shape==(22,17)and a.sum()==r['sampled_label_positions']and a.sum(1).tolist()==[counts[k]for k in data['goal_order']];g=data['goal_order'].index('make_iron_sword');j=ACTIONS.index('make_iron_sword');rows.append({'actor':actor,'lifetime_updates':r['lifetime_updates'],'all_22_target_totals_match':True,'sampled_labels':int(a.sum()),'iron_sword_action_under_iron_sword_goal':int(a[g,j]),'iron_sword_action_across_all_goals':int(a[:,j].sum())})
    if not partial:assert len(rows)==28
    emit(out,{'complete':not partial,'matched_stage_receipts':len(rows),'stages':rows});print('Archived per-command sampled totals match',len(rows),'stage receipts.')

if __name__=='__main__':
    p=argparse.ArgumentParser();subs=p.add_subparsers(dest='cmd',required=True);r=subs.add_parser('reconstruct');r.add_argument('archived_bank',type=Path);r.add_argument('new_bank',type=Path);r.add_argument('--workers',type=int,choices=(1,2,3,4),default=1);r.add_argument('--out',type=Path,required=True);v=subs.add_parser('verify');v.add_argument('sampler_table',type=Path);v.add_argument('capacity_root',type=Path);v.add_argument('--out',type=Path,required=True);v.add_argument('--partial',action='store_true');a=p.parse_args()
    if a.cmd=='reconstruct':reconstruct(a.archived_bank,a.new_bank,a.out,a.workers)
    else:verify(a.sampler_table,a.capacity_root,a.out,a.partial)
