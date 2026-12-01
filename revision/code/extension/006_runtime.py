"""Read-only original neural fixture routing; no coverage loader side effects."""
import os,sys,json,hashlib,importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2]
PROTOCOL_SHA='f3eb871072e0fd5310f4719fa5a62e829fb6bc9147ceffb27da6044fe244bc3a'
TOTAL_SECONDS=21600
SEEDS=(29001101,29001102);PRIORS=('P1','P2');STREAMS=(0,1)
ACQ=('N','legacy_ES','G');EVAL=('O','fixed_wrong','N','legacy_ES','G')
FIELDS=('pixels','hud16','achieved22','prev_action','prev_observable_achievement_delta','ego_delta','facing','episode_boundary','target_onehot5','normalized_target_age')
def save(path,row):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 temp=path.with_suffix(f'.{os.getpid()}.tmp');temp.write_text(json.dumps(row,indent=2,allow_nan=False));temp.replace(path)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def fixtures():
 sys.path.append('${PYTHON_SITE_PACKAGES}')
 import crafter
 import ruamel.yaml as yaml
 yaml.safe_load=lambda text:yaml.YAML(typ='safe',pure=True).load(text)
 root=REPO/'experiments/alpagd_rl/formal_20260810'
 os.environ.update(PC3_V11_SRC=str(root/'pc3_v11_graph_recovery'),PC3_V10_SRC=str(root/'pc3_v10_real_integration'),PC3_V9_ROOT=str(REPO))
 sys.path[:0]=[str(REPO),str(root/'pc3_v10_real_integration')]
 bases={}
 for prior,name,file in [('P1','pc3_v15_p1_evidence_seeking','run_p1_evidence_seeking.py'),('P2','pc3_v13_evidence_seeking','run_evidence_seeking.py')]:
  spec=importlib.util.spec_from_file_location('competent_'+prior,root/name/file);module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
  assert module.HORIZON==10000 and module.TARGET_WINDOW==1000
  bases[prior]=module
 return bases
