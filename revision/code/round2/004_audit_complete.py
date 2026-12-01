import json,hashlib
import neural22 as n
checks=[]
for seed in (41101001,41101002):
    folder=n.HERE/f'controller_{seed}'
    receipt=json.loads((folder/'complete.json').read_text());dev=json.loads((folder/'forced.json').read_text())
    h=hashlib.sha256((folder/'checkpoint.pt').read_bytes()).hexdigest()
    assert h==receipt['checkpoint_sha256']==dev['checkpoint_sha256']
    assert receipt['updates']==4000 and receipt['positions']==1024000
    assert sum(receipt['realized_target_positions'].values())==1024000
    assert len(dev['rows'])==64
    for row in dev['rows']:
        assert row['steps']==len(row['trace'])<=192
        assert row['hit']==bool(row['final_achievements'][row['target']])==any(s['target_count']>0 for s in row['trace'])
        assert all(0<=s['action']<17 for s in row['trace'])
    hits={t:sum(r['hit'] for r in dev['rows'] if r['target']==t) for t in ('eat_cow','make_iron_sword')}
    assert hits==dev['hits']
    checks.append({'seed':seed,'hits':hits,'checkpoint_sha256':h,'fit_seconds':receipt['seconds'],'positions_per_second':receipt['positions']/receipt['seconds'],'actual_dev_steps':sum(r['steps'] for r in dev['rows'])})
samples=[json.loads(line) for line in (n.HERE/'telemetry.jsonl').read_text().splitlines()]
util=[float(r['gpu'].split(',')[0]) for r in samples];mem=[float(r['gpu'].split(',')[2]) for r in samples]
n.save(n.HERE/'execution_audit.json',{'passed':True,'fits':checks,'expanded_gate':max(r['hits']['eat_cow'] for r in checks)>=3,'telemetry_samples':len(samples),'observed_gpu_utilization_percent':{'mean':sum(util)/len(util),'min':min(util),'max':max(util)},'observed_device_memory_peak_MiB':max(mem),'runtime_caveat':'GPU percentages are sampled actual utilization, not a guarantee of 100 percent; no synthetic loads'})
print((n.HERE/'execution_audit.json').read_text())
