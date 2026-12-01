"""Append one explicitly requested verified complete PPO stage, checkpoint-free."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path
from build_research_supplement import package_path

HERE=Path(__file__).resolve().parent
WORKSPACE=HERE.parents[1]
EXT=HERE.parent
CENSUS=EXT/'verification/controller_census'
if not __debug__:raise RuntimeError('Admission/path checks require Python without -O')
def load(path):return json.loads(path.read_text(encoding='utf-8'))
def relative(path):
    path=path.resolve(strict=True)
    assert path.is_relative_to(WORKSPACE) and path.is_file()
    return package_path(path.relative_to(WORKSPACE).as_posix())

def requested_stage(args):
    stage=getattr(args,'stage','ppo_0512')
    if args.test_ppo64 and stage!='ppo_0512':raise ValueError('--test-ppo64 conflicts with --stage ppo_2560')
    return 'ppo_0064' if args.test_ppo64 else stage

def clear_stage_pending(rows,stage):
    identifier={'ppo_0512':'independent_ppo512','ppo_2560':'independent_ppo2560'}[stage]
    return [p for p in rows if p.get('study_id')!=identifier]

def collector_transport_provenance(root):
    if not (root/'runtime_collector_transport.json').is_file():return []
    paths=[root/name for name in (
        'runtime_collector_transport.json','collector_transport_admission.py',
        'collector_transport_admission.json','collector_execution_runtime.py',
        'dual_ppo_worker_pre_collector_transport.py','dual_stages_pre_collector_transport.py',
        'verification/performance/test_rollout_transport_cuda.py',
        'verification/performance/rollout_transport_20261119_0225/receipt.json')]
    assert all(path.is_file() for path in paths),'Missing executed collector transport provenance'
    if (root/'collector_transport_usage.json').is_file():paths.append(root/'collector_transport_usage.json')
    return paths

def collector_async_provenance(root):
    if not (root/'runtime_collector_async.json').is_file():return []
    paths=[root/name for name in (
        'runtime_collector_async.json','collector_async_admission.py','collector_async_admission.json',
        'collector_finite_runtime.py','collector_async_runtime.py','collector_transport_admission_pre_async.py',
        'verification/performance/test_collector_async_cuda.py',
        'verification/performance/rollout_transport_async_20261119_0240/receipt.json')]
    assert all(path.is_file() for path in paths),'Missing executed combined collector provenance'
    if (root/'collector_async_usage.json').is_file():paths.append(root/'collector_async_usage.json')
    return paths

def collector_validation_provenance(root):
    if not (root/'runtime_collector_validation.json').is_file():return []
    paths=[root/name for name in (
        'runtime_collector_validation.json','collector_validation_admission.py','collector_validation_admission.json',
        'collector_validation_runtime.py','collector_async_admission_pre_validation.py',
        'verification/performance/rollout_transport_validation_20261119_0422/receipt.json')]
    assert all(path.is_file() for path in paths),'Missing executed collector validation provenance'
    if (root/'collector_validation_usage.json').is_file():paths.append(root/'collector_validation_usage.json')
    return paths

def collector_cpu_validation_provenance(root):
    if not (root/'runtime_collector_cpu_validation.json').is_file():return []
    paths=[root/name for name in (
        'runtime_collector_cpu_validation.json','collector_cpu_validation_admission.py','collector_cpu_validation_admission.json',
        'collector_cpu_validation_runtime.py','collector_validation_admission_pre_cpu_validation.py',
        'verification/performance/rollout_transport_cpu_validation_20261119_1604/receipt.json')]
    assert all(path.is_file() for path in paths),'Missing executed collector CPU validation provenance'
    if (root/'collector_cpu_validation_usage.json').is_file():paths.append(root/'collector_cpu_validation_usage.json')
    return paths

def collector_archive_provenance(root):
    if not (root/'runtime_collector_archive.json').is_file():return []
    paths=[root/name for name in (
        'runtime_collector_archive.json','collector_archive_admission.py','collector_archive_admission.json',
        'collector_archive_runtime.py','collector_cpu_validation_admission_pre_archive.py',
        'verification/performance/rollout_transport_archive_20261119_1635/receipt.json')]
    assert all(path.is_file() for path in paths),'Missing executed collector archive provenance'
    if (root/'collector_archive_usage.json').is_file():paths.append(root/'collector_archive_usage.json')
    return paths

def gru_graph_provenance(root):
    if not (root/'runtime_gru_graph.json').is_file():return []
    paths=[root/name for name in (
        'runtime_gru_graph.json','gru_graph_admission.py','gru_graph_admission.json',
        'gru_graph_update_runtime.py','gru_graph_actor_runtime.py','gru_graph_runtime.py',
        'dual_ppo_worker_pre_gru_graph.py',
        'verification/performance/gru_graph_actor_20261119_1706/receipt.json',
        'verification/performance/test_gru_graph_actor_cuda.py')]
    assert all(path.is_file() for path in paths),'Missing executed GRU graph provenance'
    if (root/'gru_graph_usage.json').is_file():paths.append(root/'gru_graph_usage.json')
    return paths

def assemble(args):
    base=load(args.base);assert base['schema_version']==1
    stage=requested_stage(args)
    stem=f'independent_{stage}'
    root=args.root or CENSUS/'extracted'/stem/'neucom_20261118_independent'
    finalized=CENSUS/'finalized'/stem
    verify=args.verification or (CENSUS/f'{stem}_local_verification.json' if args.test_ppo64 else finalized/'verification.json')
    census_path=args.census or (CENSUS/f'{stem}_recomputed_census.json' if args.test_ppo64 else finalized/'recomputed_census.json')
    pairs_path=args.course_pairs or (CENSUS/f'{stem}_recomputed_course_pairs.json' if args.test_ppo64 else finalized/'course_pairs.json')
    needed=(verify,census_path,pairs_path,root)
    missing=[str(p) for p in needed if not p.exists()]
    if missing:return None,{'state':'pending_required','stage':stage,'missing':missing,'inventory_written':False}
    root=root.resolve()
    verification=load(verify);census=load(census_path);pairs=load(pairs_path)
    assert verification['passed'] is True and verification['stage']==stage
    assert verification['formal_acceptance'] is True and verification['all_chains']==16
    assert verification.get('missing_count',0)==0 and not verification.get('errors',[])
    if args.test_ppo64:
        assert verification['census_recomputed_from_extracted_raw']==census_path.name
        assert verification['course_pairs_local']==pairs_path.name
    else:
        assert Path(verification['recomputed_census']).resolve()==census_path.resolve()
        assert Path(verification['course_pairs']).resolve()==pairs_path.resolve()
        assert verification['entire_census_compared_without_ignored_fields'] is True
    assert census['stage']==pairs['stage']==stage and pairs['complete_all16_census_gate'] is True
    spec=importlib.util.spec_from_file_location('admitted_course_gate',CENSUS/'course_pairs.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    indexed=module.gate(census)
    inventory=copy.deepcopy(base);by_path={e['archive_path']:e for e in inventory['files']}
    additions=[]
    def add(path,role):
        if path.is_symlink():raise ValueError('Symlink source refused')
        rel=relative(path)
        assert '/director/' not in rel and '/manuscript/' not in rel and not rel.endswith('.log')
        assert path.name not in ('primary_pipeline_process.json','runtime_prefix_cache.json')
        if rel in by_path:
            assert by_path[rel]['source_relative_path']==rel
            return
        entry={'study_id':f'independent_{stage}','source_relative_path':rel,'archive_path':rel,
            'role':role,'size_bytes':path.stat().st_size,'missing_runtime_dependencies':[]}
        if role=='provenance_only' and path.suffix=='.py':
            entry['missing_runtime_dependencies']=['Execution-only source requires original environment/modules/checkpoints; not used by checkpoint-free numerical reproduction.']
        if path.name=='course_pairs.py':entry['missing_runtime_dependencies']=['Original CLI needs excluded .pt files; supported numeric reuse is via reproduce_course_pairs.py importing gate/analyze.']
        by_path[rel]=entry;additions.append(entry)
    for chain in indexed.values():
        folder=root/'primary_measurement'/stage/chain['controller']/chain['perturbation']/f"stream_{chain['stream']}"
        for phase in ('canonical','acquisition','frozen'):
            scheduled=set(chain['eligible'][phase]+chain['excluded'][phase])
            for world in chain['eligible'][phase]:add(folder/phase/f'world_{world}.json','raw_policy_world_result')
            for path in (folder/phase).glob('world_*.json'):
                assert int(path.stem.split('_')[1]) in scheduled
                add(path,'raw_policy_world_result')
    ledger=root/'common_prepolicy_exclusions'
    if ledger.exists():
        for path in ledger.glob('*.json'):add(path,'common_prepolicy_exclusion')
    for path in (verify,census_path,pairs_path):add(path,'finalized_numeric_verification_or_result')
    for name in ('course_pairs.py','reproduce_course_pairs.py'):add(CENSUS/name,'stdlib_numeric_source')
    add(Path(__file__),'inventory_assembly_source')
    for name in ('PROTOCOL.md','stages.py','priority_overrides.py','evaluate_queue.py','primary_pipeline.py'):
        add(root/name,'provenance_only')
    if not args.test_ppo64:
        for path in collector_transport_provenance(root):add(path,'provenance_only')
        for path in collector_async_provenance(root):add(path,'provenance_only')
        for path in collector_validation_provenance(root):add(path,'provenance_only')
        for path in collector_cpu_validation_provenance(root):add(path,'provenance_only')
        for path in collector_archive_provenance(root):add(path,'provenance_only')
        for path in gru_graph_provenance(root):add(path,'provenance_only')
        for name in ('stages_pre_cache.py','activate_prefix_cache.py','prefix_cache_runtime.py','prefix_cache.json'):
            add(root/name,'provenance_only')
        for name in ('dual_stages.py','dual_stages_work_conserving.py','dual_ppo_worker.py','dual_ppo_runtime.py'):
            if (root/name).is_file():add(root/name,'provenance_only')
        for name in ('primary_pipeline_borrowing.py','activate_primary_borrowing.py',
                     'primary_cpu_borrowing.json','primary_pipeline_planned_retirement_12to16.json'):
            if (root/name).is_file():add(root/name,'provenance_only')
        for name in ('benchmark_prefix_cache.py','benchmark_prefix_cache.json','benchmark_prefix_cache_serial.py',
                     'benchmark_prefix_cache_serial.json','smoke_prefix_cache_runtime.py','prefix_cache_runtime_smoke.json'):
            add(root/'verification/performance'/name,'provenance_only')
    add(root/'comparable'/stage/'ready.json','all_cell_equal_stage_marker')
    add(root/f'primary_{stage}_complete.json','all16_producer_completion_not_scientific_admission')
    staging=root/'primary_staging'/stage
    for cell in (f'{p}_{s}' for p in ('ABCDE','BACDE') for s in (2026111801,2026111802)):
        add(staging/f'{cell}.json','immutable_cell_identity_no_weights')
    for shard in range(16):add(staging/f'primary_complete_shard{shard}.json','fixed_shard_completion')
    inventory['files'].extend(additions)
    if not args.test_ppo64:
        inventory['pending_required']=clear_stage_pending(inventory.get('pending_required',[]),stage)
    assert not args.test_ppo64 or inventory.get('pending_required')==base.get('pending_required')
    notes=inventory.setdefault('notes',{})
    command=f"python -B {relative(CENSUS/'reproduce_course_pairs.py')} --census {relative(census_path)} --root {root.relative_to(WORKSPACE).as_posix()} --output reproduced_{stage}_course_pairs.json"
    if args.test_ppo64:command+=' --test-ppo64'
    else:command+=' --stage '+stage
    notes.setdefault('numerical_reproduction',{}).setdefault('entrypoints',[]).append(command)
    notes['appended_stage']={'stage':stage,'test_only':args.test_ppo64,'verification':relative(verify),
        'command':command,'runtime_dependencies':['Python 3.10+ standard library'],
        'checkpoint_bytes_checked_by_reproducer':False,'original_admission_retained_in_verification':True}
    notes['selected_file_count']=len(inventory['files'])
    notes['selected_source_bytes']=sum(e['size_bytes'] for e in inventory['files'])
    notes['selected_source_MiB']=notes['selected_source_bytes']/1048576
    notes['study_size_estimates']={}
    for entry in inventory['files']:
        group=notes['study_size_estimates'].setdefault(entry['study_id'],{'files':0,'source_bytes':0})
        group['files']+=1;group['source_bytes']+=entry['size_bytes']
    if not args.test_ppo64:notes['blockers']=[b for b in notes.get('blockers',[]) if not b.startswith('PPO'+str(int(stage.split('_')[1]))+' is required and pending')]
    return inventory,{'state':'admitted_stage_append_ready','stage':stage,'added_files':len(additions),
        'total_files':len(inventory['files']),'source_bytes':notes['selected_source_bytes'],
        'test_only':args.test_ppo64,'pending_required':inventory.get('pending_required',[]),'inventory_written':False}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,default=HERE/'extension_evidence_files.json')
    for flag in ('root','verification','census','course-pairs','output'):parser.add_argument('--'+flag,type=Path)
    parser.add_argument('--test-ppo64',action='store_true')
    parser.add_argument('--stage',choices=('ppo_0512','ppo_2560'),default='ppo_0512')
    args=parser.parse_args()
    if args.test_ppo64 and args.stage!='ppo_0512':parser.error('--test-ppo64 conflicts with --stage ppo_2560')
    inventory,status=assemble(args)
    if args.output and inventory is not None:
        output=args.output.resolve()
        assert output.is_relative_to(HERE) and output.suffix=='.json' and output!=args.base.resolve()
        with output.open('x',encoding='utf-8') as f:json.dump(inventory,f,indent=2,allow_nan=False)
        status.update(inventory_written=True,output=str(output))
    print(json.dumps(status))

if __name__=='__main__':main()
