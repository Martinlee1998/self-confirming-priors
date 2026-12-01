"""Reconstruct the four shared starting states and verify pre-recorded parameter digests."""
import argparse,hashlib,json
from pathlib import Path
import torch
from teacher import HERE,TARGETS
from neural22 import make_model

def main():
    p=argparse.ArgumentParser();p.add_argument('new_directory',type=Path);a=p.parse_args();a.new_directory.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);known=json.loads((HERE/'initialization_and_teacher_exposure.json').read_text())['init_cpu_parameter_and_buffer_sha256'];rows=[]
    for seed in range(42110001,42110005):
        torch.manual_seed(seed);s=make_model().state_dict();digest=hashlib.sha256()
        for k,v in sorted(s.items()):
            digest.update(k.encode()+b'\0');digest.update(str(v.dtype).encode()+b'\0');digest.update(str(tuple(v.shape)).encode()+b'\0');digest.update(v.detach().contiguous().numpy().tobytes())
        assert digest.hexdigest()==known[str(seed)];dest=a.new_directory/f'initial_{seed}.pt';torch.save({'seed':seed,'completed_updates':0,'model':dict(s),'target_order':TARGETS,'reconstructed_from_verified_constructor':True},dest);rows.append({'seed':seed,'canonical_state_sha256':digest.hexdigest(),'file':dest.name,'checkpoint_sha256':hashlib.sha256(dest.read_bytes()).hexdigest()})
    with (a.new_directory/'manifest.json').open('x')as f:json.dump({'retrospectively_reconstructed':True,'matched_two_prior_independent_constructions':True,'distinct_initializations':4,'states':rows},f,indent=2);f.write('\n')
    print('Four independent zero-update CPU states reconstructed and matched to recorded digests.')
if __name__=='__main__':main()
