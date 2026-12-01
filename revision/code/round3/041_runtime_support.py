"""Capture only imported scientific source; optionally resolve a portable rerun."""
from argparse import ArgumentParser
import importlib
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import sys
import run

V9 = 'alpagd-pc3-v9-observation-consistent-20260818-r1'
V10 = 'pc3_v10_real_20260820'
V11 = 'pc3_v11_graph_recovery_20260826'
ROOTS = {V9,V10,V11,'pc3_v13_evidence_seeking_20260827','pc3_v15_p1_evidence_seeking_20260828',
         'pc3_v16_sea_adapted_20260828','pc3_v18_selector_fixtures_20260828'}


def capture(root):
    assert not root.exists()
    run.ensure_sources()
    for name in ('pc3_v9_observation_consistent.model','runtime.patching'):
        importlib.import_module('experiments.alpagd_rl.formal_20260810.'+name)
    import crafter
    files=set()
    for module in list(sys.modules.values()):
        source=getattr(module,'__file__',None)
        if not source:
            continue
        path=Path(source).resolve()
        try:
            rel=path.relative_to(run.ARCHIVE)
        except ValueError:
            continue
        if (rel.parts[0] not in ROOTS or path.suffix!='.py' or not path.is_file()
                or 'venv' in rel.parts or 'artifacts' in rel.parts):
            continue
        files.add(path)
        config=path.parent/'protocol.json'
        if config.is_file():
            files.add(config)
    rules=Path(run.RULES.__file__).parent/'protocol.json'
    assert rules.is_file()
    files.add(rules)
    packages={}
    for library in ('numpy','torch','crafter','imageio','Pillow','ruamel.yaml','opensimplex','gym','gymnasium'):
        try:
            packages[library]=metadata.version(library)
        except metadata.PackageNotFoundError:
            pass
    crafter_root=Path(crafter.__file__).resolve().parent
    pins={name:run.sha(crafter_root/name) for name in ('engine.py','env.py','objects.py','worldgen.py','data.yaml')}
    out={}
    for f in sorted(files):
        rel=f.relative_to(run.ARCHIVE)
        dest=root/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,dest)
        out[rel.as_posix()]=run.sha(dest)
    manifest=dict(schema='neucom-r3-runtime-source-v1',python=sys.version.split()[0],packages=packages,
        cuda_build=run.torch.version.cuda,sources=out,crafter_source_sha256=pins,
        checkpoint_expectation='Supply original trusted weights separately; use per-controller model.json SHA256. '
                               'Files below checkout root: artifacts/four_controller_bc_r1/controller_<id>/ppo_latest.pt.',
        requirements='Linux multiprocessing fork, compatible CUDA GPU/driver, imported dependencies preinstalled. '
                     'Uses the frozen native Crafter pin and formal patch, not a fallback implementation.')
    run.save(root/'RUNTIME_MANIFEST.json',manifest)
    print(json.dumps(dict(runtime_sources=len(out),packages=packages,cuda_build=run.torch.version.cuda)))


def relocate(runtime, checkpoints):
    # Change only install locations. The experiment protocol and RNG code do not change.
    run.ARCHIVE=runtime.resolve()
    os.environ.update(PC3_V9_ROOT=str(run.ARCHIVE/V9),PC3_V10_SRC=str(run.ARCHIVE/V10/'src'),
                      PC3_V11_SRC=str(run.ARCHIVE/V11/'src'))
    if checkpoints is not None:
        os.environ['PC3_V10_ROOT']=str(checkpoints.resolve())


def main():
    parser=ArgumentParser()
    parser.add_argument('mode',choices=('capture','check','rerun'))
    parser.add_argument('--runtime',type=Path,required=True)
    parser.add_argument('--checkpoints',type=Path)
    parser.add_argument('--evidence',type=Path,default=Path('formal'))
    flags,rest=parser.parse_known_args()
    if flags.mode=='capture':
        assert not rest
        capture(flags.runtime)
        return
    relocate(flags.runtime,flags.checkpoints)
    if flags.mode=='check':
        assert not rest
        import checks
        checks.main()
        return
    assert flags.checkpoints is not None
    checkpoint_dir=flags.checkpoints/'artifacts'/'four_controller_bc_r1'
    for controller in run.CONTROLLERS:
        receipt=run.read(flags.evidence/str(controller)/'model.json')
        assert run.sha(checkpoint_dir/f'controller_{controller}'/'ppo_latest.pt')==receipt['sha256']
    sys.argv=[sys.argv[0],*rest]
    run.main()


if __name__=='__main__':
    main()
