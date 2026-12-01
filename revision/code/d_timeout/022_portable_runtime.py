"""Prepare a fresh D execution workspace from the released archives; check it without a rollout."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent
V9='alpagd-pc3-v9-observation-consistent-20260818-r1'
TARGETS=('place_table','make_wood_pickaxe','collect_stone','make_stone_pickaxe','collect_iron')
def read(p):return json.loads(Path(p).read_text('utf8'))
def sha(b):return hashlib.sha256(b).hexdigest()
def prepare(archive,work):
    pins=read(HERE/'portable_source_pins.json'); source=HERE.parent/'execution_source'
    if work.exists():raise FileExistsError(work)
    with ZipFile(archive) as z:
        content={}
        for n,digest in pins['members'].items():
            assert not PurePosixPath(n).is_absolute() and '..' not in PurePosixPath(n).parts
            content[n]=z.read(pins['prefix']+n);assert sha(content[n])==digest,n
    work.mkdir(parents=True);shutil.copytree(source,work/'execution_source')
    for n,b in content.items():
        p=work/'runtime'/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
    bdir=work/'execution_source/formal';bdir.mkdir();shutil.copyfile(HERE/'admitted_bank.json',bdir/'bank.json')
    print(json.dumps(dict(prepared=True,source_members=len(content),work=str(work))))

def source(work):
    runtime=work/'runtime'; code=work/'execution_source';pins=read(HERE/'portable_source_pins.json')
    for n,d in pins['members'].items():assert sha((runtime/n).read_bytes())==d,n
    os.environ.update(MEND_EXPERIMENT_ROOT=str(runtime),D_MATCHED_ENGINE=str(code/'matched_source'),
       PC3_V9_ROOT=str(runtime/V9),PC3_V10_SRC=str(runtime/'pc3_v10_real_20260820/src'),
       PC3_V11_SRC=str(runtime/'pc3_v11_graph_recovery_20260826/src'),PC3_V10_ROOT=str(runtime/'pc3_v10_real_20260820'))
    sys.path.insert(0,str(code));import launch
    assert Path(launch.__file__).resolve().parent==code
    launch.setup();ref=launch.guard_sources();launch.trigger_fixture(ref)
    # Fail closed if an installed historic project accidentally supplied an omitted source.
    for n,mod in tuple(sys.modules.items()):
        if n.startswith('experiments.alpagd_rl.') and getattr(mod,'__file__',None):
            assert runtime in Path(mod.__file__).resolve().parents,(n,mod.__file__)
    import crafter
    for n,d in read(runtime/'RUNTIME_MANIFEST.json')['crafter_source_sha256'].items():
        assert sha((Path(crafter.__file__).resolve().parent/n).read_bytes())==d,n
    return launch

def released(launch,work,actor,device):
    import torch
    root=HERE/'model_release';m=read(root/'model_manifest.json');entry=next(e for e in m['models'] if e['actor']==actor)
    for n,d in m['architecture'].items():assert sha((work/'runtime'/V9/n).read_bytes())==d,n
    module=importlib.import_module('experiments.alpagd_rl.formal_20260810.pc3_v9_observation_consistent.model')
    assert (work/'runtime') in Path(module.__file__).resolve().parents
    ckfile=root/entry['file'];assert sha(ckfile.read_bytes())==entry['file_sha256']
    ck=torch.load(ckfile,map_location='cpu',weights_only=True)
    assert ck['actor']==actor and ck['role']==entry['role'] and tuple(ck['target_order'])==TARGETS
    assert ck['source_checkpoint_sha256']==entry['source_checkpoint_sha256']
    model=module.TargetFreeRecurrentPolicy();model.load_state_dict(ck['state_dict'],strict=True)
    return model.requires_grad_(False).to(device).eval(),dict(actor=actor,role=entry['role'],path=str(ckfile),
        sha256=entry['file_sha256'],source_checkpoint_sha256=entry['source_checkpoint_sha256'])

def fixture(model):
    import torch
    t,b=2,5;ix=torch.arange(t*b);a=(torch.arange(t*b*22).reshape(t,b,22)%7==0).float()
    data=dict(pixels=(torch.arange(t*b*64*64*3)%251).reshape(t,b,64,64,3).byte(),
              hud16=(torch.arange(t*b*16)%8).reshape(t,b,16).float(),achieved22=a,
              prev_action=(ix%17-1).reshape(t,b),prev_observable_achievement_delta=a*.25,
              ego_delta=torch.zeros(t,b,2),facing=torch.ones(t,b,2),episode_boundary=(ix<b).reshape(t,b),
              target_onehot5=torch.eye(5)[ix%5].reshape(t,b,5),normalized_target_age=(ix/1000).reshape(t,b))
    with torch.inference_mode():return model(**data)['policy_logits'].detach().cpu().contiguous()

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','check','kat','formal'));p.add_argument('--work',type=Path,required=True)
    p.add_argument('--round3',type=Path);p.add_argument('--actor',type=int);p.add_argument('--out',type=Path);v=p.parse_args();work=v.work.resolve()
    if v.mode=='prepare':
        assert v.round3 and v.actor is None;prepare(v.round3,work);return
    if v.mode=='check':os.environ['CUDA_VISIBLE_DEVICES']=''
    l=source(work); import torch
    if v.mode=='check':
        reference=read(HERE/'cpu_logits_reference.json');results=[]
        assert tuple(x['actor'] for x in reference['actors'])==tuple(l.ACTORS)
        for entity in reference['actors']:
            actor=entity['actor'];m,identity=released(l,work,actor,'cpu');y=fixture(m);v0=torch.tensor(entity['logits'],dtype=y.dtype).reshape(y.shape)
            assert identity['source_checkpoint_sha256']==entity['source_checkpoint_sha256'] and list(y.shape)==reference['shape']
            torch.testing.assert_close(y,v0,atol=1e-5,rtol=1e-5)
            results.append(dict(actor=actor,source_checkpoint_sha256=identity['source_checkpoint_sha256'],
                bitwise_equal=bool(torch.equal(y,v0)),maximum_absolute_logit_difference=float((y-v0).abs().max()),values=y.numel()))
        assert not torch.cuda.is_initialized()
        obj=dict(checked=True,package_sources='guarded',native_episodes=0,gpu_initialized=False,actors=results)
        if v.out:
            with v.out.open('x',encoding='utf8') as h:json.dump(obj,h,indent=2)
        print(json.dumps(obj));return
    if v.mode=='formal':
        assert v.actor in l.ACTORS and (work/'execution_source/kat/passed.json').is_file()
    else:assert v.actor is None
    # setup() has already run and checked both scalar and transport source digests.
    l.setup=lambda:None;l.load_actor=lambda actor:released(l,work,actor,'cuda')
    sys.argv=[sys.argv[0],v.mode,'--workers','3','--eval-width','8','--alloc','.15']+(['--actor',str(v.actor)] if v.actor is not None else [])
    l.main()

if __name__=='__main__':main()
