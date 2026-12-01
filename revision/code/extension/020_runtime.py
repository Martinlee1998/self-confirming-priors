"""Isolated public-schema/runtime routing; no old launchers or Env construction."""
import os,sys,json,hashlib,importlib.util,time,datetime,signal
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2]
V10=REPO/'experiments/alpagd_rl/formal_20260810/pc3_v10_real_integration'
CANONICAL=HERE.parent/'teacher_coverage_extension'
PROTOCOL_SHA='8e2c5530c81425c500ce3dc542c2ce7833591d8031ac0912100cf5f9ab32ff25'
TOTAL_SECONDS=28800
SEEDS=(29001101,29001102);COURSES=('ABCDE','BACDE');PRIORS=('P1','P2');STREAMS=(0,1)
ACQ=('N','legacy_ES','G');EVAL=('O','fixed_wrong','N','legacy_ES','G')
FIELDS=('pixels','hud16','achieved22','prev_action','prev_observable_achievement_delta','ego_delta','facing','episode_boundary','target_onehot5','normalized_target_age')
NAMES=dict(zip('ABCDE',('place_table','make_wood_pickaxe','collect_stone','make_stone_pickaxe','collect_iron')))
sys.path.append('${PYTHON_SITE_PACKAGES}')
# Resolve the existing installed engine BEFORE adding the repository vendor path.
import crafter
import ruamel.yaml as yaml
yaml.safe_load=lambda text:yaml.YAML(typ='safe',pure=True).load(text)
sys.path[:0]=[str(REPO),str(V10)]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
digest=sha
def save(path,row):
    path=Path(path);assert HERE.resolve() in path.resolve().parents
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(row,indent=2,allow_nan=False));os.replace(temp,path)
_CLOCK=None
def clock():
    global _CLOCK
    if _CLOCK is None:_CLOCK=json.loads((HERE/'GO.json').read_text())
    return _CLOCK
def deadline():return datetime.datetime.fromisoformat(clock()['absolute_deadline_utc']).timestamp()
def deadline_check():
    if time.time()>=deadline():raise TimeoutError('original strong-course absolute deadline')
def arm_alarm():
    remaining=deadline()-time.time()
    if remaining<=0:raise TimeoutError('original strong-course deadline')
    def stop(sig,frame):raise TimeoutError('strong-course absolute SIGALRM')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,remaining)
    signal.signal(signal.SIGTERM,lambda sig,frame:(_ for _ in ()).throw(InterruptedError('owned child shutdown')))
def setup_dependencies():
    return crafter
def fixtures():
    setup_dependencies();root=REPO/'experiments/alpagd_rl/formal_20260810'
    os.environ.update(PC3_V11_SRC=str(root/'pc3_v11_graph_recovery'),PC3_V10_SRC=str(V10),PC3_V9_ROOT=str(REPO))
    bases={}
    for prior,name,file in [('P1','pc3_v15_p1_evidence_seeking','run_p1_evidence_seeking.py'),('P2','pc3_v13_evidence_seeking','run_evidence_seeking.py')]:
        spec=importlib.util.spec_from_file_location('strong_course_'+prior,root/name/file);module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
        assert module.HORIZON==10000 and module.TARGET_WINDOW==1000;bases[prior]=module
    return bases
