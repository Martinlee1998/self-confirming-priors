"""Extract-once portability verification. Never executes provider requests or training."""
import json
from pathlib import Path
import subprocess
import sys
import zipfile
HERE=Path(__file__).resolve().parent
def main():
    out=HERE/'extracted_validation'; out.mkdir(exist_ok=True)
    archives=['Extension_evidence_20261119_round2_complete.zip','Round2_evidence_20261119.zip']
    checks={}
    for name in archives:
        with zipfile.ZipFile(HERE/name) as z:
            assert len(z.namelist())==len(set(z.namelist()))
            assert z.testzip() is None
            # Windows extended paths avoid inherited extension archive's long member names.
            z.extractall('\\\\?\\'+str(out.resolve()) if sys.platform=='win32' else out)
            checks[name]=dict(crc_pass=True,members=len(z.infolist()),bytes=(HERE/name).stat().st_size)
    rd=out/'revision_neucom_20261119_round2'; runs=[]
    commands=[[sys.executable,str(rd/'packaging/offline_replay.py')], [sys.executable,'-m','unittest','test_capture_compare.py'],[sys.executable,'-m','unittest','test_evidence_repairs.py']]
    cwds=[out,rd/'api_semantics',rd/'verification']
    for cmd,cwd in zip(commands,cwds):
        r=subprocess.run(cmd,cwd=cwd,text=True,capture_output=True)
        runs.append(dict(command=Path(cmd[-1]).name,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr))
    result=dict(passed=all(r['returncode']==0 for r in runs),archives=checks,extracted_runs=runs,checkpoint_smoke=json.loads((HERE/'checkpoint_replay_validation.json').read_text()),no_api_training_or_installs=True)
    (HERE/'evidence_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
