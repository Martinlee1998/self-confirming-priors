"""Offline round trip from the published field-projected trajectories, not the private transport."""
import argparse,json,subprocess,sys,tempfile
from pathlib import Path

def check(root):
    root=root.resolve();cap=root/'experiments/capacity';tim=root/'experiments/request_timing';res=cap/'results';results={}
    tasks=[('b_results.json',[cap/'reduce.py',cap]),('b40_results.json',[cap/'reduce.py',cap,'--continued']),('c_results.json',[tim/'reduce.py','timing',tim,'--complete']),('dev_results.json',[tim/'reduce.py','dev',tim,'--complete']),('dev40_results.json',[tim/'reduce.py','dev',tim,'--complete','--continued']),('matched_parent_child.json',[cap/'parent_child.py',root/'experiments'])]
    with tempfile.TemporaryDirectory(prefix='native22-published-check-')as temp:
        for name,cmd in tasks:
            out=Path(temp)/name;subprocess.run([sys.executable,'-B',*map(str,cmd),'--out',str(out)],check=True);actual=json.loads(out.read_text());expected=json.loads((res/name).read_text());assert actual==expected,name;results[name]=True
        out=Path(temp)/'fixed_replay.json';subprocess.run([sys.executable,'-B',str(cap/'audit_fixed_replays.py'),str(cap),'--out',str(out)],check=True);physical=json.loads(out.read_text());assert physical['complete'] and physical['raw_replay_ledger_consistent']
    inventory=json.loads((root/'BC_INVENTORY.json').read_text());n=inventory['physical_cost_from_full_reducers']['total_policy_episodes'];assert n==66560
    return {'all_recomputed_tables_equal':all(results.values()),'complete_tables':results,'policy_episodes':n,'fixed_replay_receipts_match_raw_actions':True,'actual_recorded_fixed_replay_discrepancies':physical['recorded_discrepancies'],'uses_simulator_model_network_or_historical_archives':False}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('evidence_root',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=check(a.evidence_root)
    with a.out.open('x')as f:json.dump(r,f,indent=2);f.write('\n')
    print('Published raw-data round trip complete:',r['policy_episodes'])
