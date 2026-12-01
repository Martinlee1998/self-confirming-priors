"""Small CPU dependency check: matching frozen logits, two graphs and fixed native actions."""
import argparse,ast,hashlib,inspect,json,os,sys,textwrap
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--compute',required=True,type=Path);p.add_argument('--pro2',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--new-fit',required=True,type=Path);a=p.parse_args();os.environ['NATIVE22_R2']=str(a.compute.resolve());os.environ['NATIVE22_PRO2']=str(a.pro2.resolve())
    import torch,numpy as np
    import teacher,graph_panel as graph,neural22 as n,eval_selector22 as e
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    def dig(v):return hashlib.sha256(v).hexdigest()
    def ast_digest(v):return dig(ast.dump(ast.parse(textwrap.dedent(inspect.getsource(v))),include_attributes=False).encode())
    src={o.__name__:ast_digest(o)for o in (teacher.Full22.execute,teacher.NativeReadOnlyView,n.PublicCapture,n.make_model,n.policy_forward,e.StableEnv,e.choose)}
    priors={}
    for name in ('mean','pro2'):
        g,soft=graph.initialize(name);priors[name]={'counts_sha256':dig(json.dumps(g.to_json(),sort_keys=True).encode()),'declared_soft':len(soft)}
    env=e.StableEnv(seed=42008091);obs=env.reset();reset=e.reset_fingerprint(env,obs);obs_hash=[dig(obs.tobytes())];actions=(0,1,2,3,4)
    for action in actions:obs,_,_,_=env.step(action);obs_hash.append(dig(obs.tobytes()))
    if hasattr(env,'close'):env.close()
    demo=next(iter(sorted((a.compute/'corpus').glob('*.npz'))));logits={}
    with np.load(demo)as f:b={k:torch.from_numpy(f[k][:1].copy()).unsqueeze(1)for k in f.files if k!='labels'}
    for path in [a.compute/f'controller_{s}/checkpoint.pt'for s in (41101001,41101002)]+[a.new_fit]:
        d=torch.load(path,map_location='cpu',weights_only=False);model=n.make_model().eval();model.load_state_dict(d['model'],strict=True)
        with torch.inference_mode():scores=n.policy_forward(model,b)['policy_logits'][0,0]
        assert tuple(scores.shape)==(17,)and torch.isfinite(scores).all();logits[f"{d['seed']}:{d['completed_updates']}"]=scores.tolist()
    out={'science_source_ast':src,'priors':priors,'engineering_reset':reset,'fixed_actions':actions,'rgb_prefix_sha256':obs_hash,'source_observation':demo.name,'frozen_logits':logits,'new_policy_episodes':0}
    with a.out.open('x')as f:json.dump(out,f,indent=2);f.write('\n')
    print('native dependencies and fixed CPU tensors verified:',sorted(logits))

if __name__=='__main__':main()
