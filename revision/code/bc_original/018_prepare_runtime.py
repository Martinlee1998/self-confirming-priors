"""Build the isolated B/C native dependency tree from four prior evidence ZIPs."""
import argparse,hashlib,json,re,zipfile
from pathlib import Path

R2='Round2_evidence_20261119_release.zip';R3='Round3_evidence_20261120.zip';EXT='Extension_evidence_20261119_round2_complete.zip';R1='Original_revision_evidence_Nov17.zip'
COMP='revision_neucom_20261119_round2/compute/';PKG='revision_neucom_20261119_round2/packaging/';PIN=PKG+'pinned_project/';EARLY='revision_neucom_20261117/experiments/real_priors/';LATE='revision_neucom_20261118_extension/experiments/native_blind/';FP='experiments/alpagd_rl/formal_20260810/'
PINS=(FP+'oracle/frontier.py',FP+'pc3_v11_graph_recovery/run_graph_recovery.py',FP+'pc3_v13_evidence_seeking/protocol.json',FP+'pc3_v13_evidence_seeking/run_evidence_seeking.py',FP+'pc3_v9_observation_consistent/model.py',FP+'pc3_v9_observation_consistent/observable.py',FP+'training/memory.py',FP+'training/models.py')

def stage(archives,dest):
    assert all((archives/n).is_file()for n in (R1,EXT,R2,R3));dest.mkdir(parents=True,exist_ok=False);source_rows=[];counter={}
    def one(z,n,member,rel,transform=None):
        assert '..'not in Path(rel).parts and not Path(rel).is_absolute();old=z.read(member);new=transform(old) if transform else old;path=dest/rel;path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb')as f:f.write(new)
        counter[n]=counter.get(n,0)+1
        # Raw tensor/weights are already inventoried in their prior release; do not hash every array again.
        if not (rel.startswith('compute/corpus/') or rel.endswith('checkpoint.pt')):
            source_rows.append(dict(archive=n,member=member,local=rel,source_sha256=hashlib.sha256(old).hexdigest(),staged_sha256=hashlib.sha256(new).hexdigest()))
    def relocate(data):
        text=data.decode();head='BASE=HERE.parent/\'project\'\nPUBLIC=BASE\nsys.path[:0]=[str(BASE),str(BASE/\'revision_neucom_20261118_extension/experiments/native_blind\'),str(BASE/\'revision_neucom_20261117/experiments/real_priors\')]\n';text,n=re.subn(r'^BASE=Path\([^\n]+\)\nPUBLIC=Path\([^\n]+\)\nsys\.path\[:0\]=[^\n]+\n',head,text,flags=re.M);assert n==1;return text.encode()
    with zipfile.ZipFile(archives/R2)as z:
        one(z,R2,COMP+'neural22.py','compute/neural22.py',relocate);one(z,R2,COMP+'eval_selector22.py','compute/eval_selector22.py');one(z,R2,PKG+'requirements-replay.txt','requirements-replay.txt')
        for member in PINS:one(z,R2,PIN+member,'project/'+member)
        for seed in (41101001,41101002):one(z,R2,COMP+f'controller_{seed}/checkpoint.pt',f'compute/controller_{seed}/checkpoint.pt')
        selected=[x for x in z.namelist()if re.fullmatch(re.escape(COMP)+r'corpus/\d+\.(npz|json)',x)];assert sum(x.endswith('.json')for x in selected)==512 and sum(x.endswith('.npz')for x in selected)==511
        for member in selected:one(z,R2,member,'compute/'+member[len(COMP):])
        for rel in ('corpus/summary.json','selector22_formal/acquisition.jsonl'):one(z,R2,COMP+rel,'compute/'+rel)
    with zipfile.ZipFile(archives/EXT)as z:
        one(z,EXT,LATE+'run_native_blind.py','project/'+LATE+'run_native_blind.py')
        for n in (1,2,3):
            rel=f'results/alpagd_g7_prompt_schema_repair_capture_v1/parsed_outputs/repair_prior_{n}.json';one(z,EXT,rel,'project/'+rel)
    with zipfile.ZipFile(archives/R1)as z:
        for name in ('planner_feasibility.py','downstream_sensitivity.py','audit_real_priors.py'):one(z,R1,EARLY+name,'project/'+EARLY+name)
    with zipfile.ZipFile(archives/R3)as z:
        prefix='revision_neucom_20261120_round3/experiments/matched_comparators/runtime_source/alpagd-pc3-v9-observation-consistent-20260818-r1/'
        for name in ('planner.py','schema.py'):
            rel=FP+'q0_state_bank/'+name;one(z,R3,prefix+rel,'project/'+rel)
        one(z,R3,'revision_neucom_20261120_round3/experiments/api_cohort/parsed/pro_2.json','priors/pro_2.json')
    with (dest/'manifest.json').open('x')as f:json.dump({'archive_members_copied':counter,'historical_scheduled_maps':512,'nonempty_historical_demonstrations':511,'legacy_checkpoint_seeds':[41101001,41101002],'source_files':source_rows},f,indent=2);f.write('\n')
    print('Prepared native runtime:',counter)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('prior_zips',type=Path);p.add_argument('new_destination',type=Path);a=p.parse_args();stage(a.prior_zips,a.new_destination)
