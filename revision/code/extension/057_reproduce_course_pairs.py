"""Checkpoint-free numerical reproduction, not a fresh checkpoint admission."""
import argparse
import json
from pathlib import Path
from course_pairs import analyze, gate, load

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--census',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--test-ppo64',action='store_true')
    parser.add_argument('--stage',choices=('ppo_0512','ppo_2560'),default='ppo_0512')
    args=parser.parse_args()
    if args.test_ppo64 and args.stage!='ppo_0512':parser.error('--test-ppo64 conflicts with --stage ppo_2560')
    census=load(args.census)
    expected='ppo_0064' if args.test_ppo64 else args.stage
    assert census['stage']==expected
    gate(census)
    root=args.root.resolve();output=args.output.resolve()
    assert root!=output and root not in output.parents
    if output.exists():raise FileExistsError(output)
    def reader(chain,phase,world):
        return load(root/'primary_measurement'/expected/chain['controller']/chain['perturbation']/f"stream_{chain['stream']}"/phase/f'world_{world}.json')
    result=analyze(census,reader)
    result['inputs']={'census':str(args.census),'root':str(args.root)}
    result['reproduction']={'numeric_reproduction_from_archived_logs':True,
        'checkpoint_bytes_checked':False,'fresh_scientific_admission':False,
        'test_ppo64_only':args.test_ppo64,'runtime':'Python standard library only'}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({'stage':expected,'numeric_reproduction':True,
                      'checkpoint_bytes_checked':False,'output':str(output)}))

if __name__=='__main__':main()
