"""Extract just the frozen graphs used by the opening request experiment."""
import argparse
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

FITS = range(42110001,42110005)
FIELDS = ('seed','stream','ordinal','reset_state_sha256','reset_rgb_sha256',
          'primitive_uniform_sha256','decision_uniform_sha256','actions',
          'native_steps','native_return','first_hit_steps','decisions','stop_reason')


def refs(archive,fit,arm):
    prefix = f'native22/S_{fit}/schedule_' if arm=='E' else f'lookahead/X_{fit}/lookahead_'
    for name in sorted(archive.namelist()):
        if not (name.startswith(prefix) and name.endswith('.jsonl.gz')):
            continue
        with archive.open(name) as f, gzip.GzipFile(fileobj=f) as stream:
            for line in stream:
                r = json.loads(line)
                if r['source_arm']=='ES_paired':
                    yield r


def extract(old,new,fit):
    control = json.loads(old.read(f'native22/S_{fit}/contract.json'))
    restore = json.loads(new.read(f'lookahead/X_{fit}/contract.json'))
    for k in ('target_order','fit','checkpoint_sha256','target_window','width','native_steps','decision_limit'):
        assert control[k] == restore[k]
    snapshots = json.loads(old.read(f'native22/I_{fit}/intervention_graphs.json'))
    lookup = {(r['stream'],r['arm']):r['graph'] for r in snapshots}
    decoded,bank = {},{}
    for tag,archive in (('E',old),('R',new)):
        count = set()
        for r in refs(archive,fit,tag):
            assert r['fit']==fit and r['cut']==64
            s,i = r['stream'],r['ordinal']
            assert (s,i) not in count
            count.add((s,i))
            assert bank.setdefault(i,r['seed'])==r['seed']
            k = 'ES_paired' + ('_drop_spurious' if tag=='R' else '')
            g = lookup[s,k]
            assert r['graph_start']==r['graph_end']==g
            decoded.setdefault(str(s),{})[tag]=g
        assert count=={(s,i) for s in range(4) for i in range(1,65)}
    maps=[bank[i] for i in range(1,65)]
    assert maps==list(range(maps[0],maps[0]+64)) and maps[0]!=42611000
    return dict(fit=fit, checkpoint=control['checkpoint_sha256'], targets=control['target_order'],
                original_maps=maps, fresh_maps=list(range(42611000,42611064)), graphs=decoded)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if not __debug__:p.error('Run without -O')
    args.out.mkdir(exist_ok=True,parents=True)
    with ZipFile(args.assets/'Native22_records.zip') as old, ZipFile(args.assets/'Lookahead_records.zip') as new:
        for fit in FITS:
            data=extract(old,new,fit)
            (args.out/f'{fit}.json').write_text(json.dumps(data,separators=(',',':'))+'\n', encoding='utf8')
            print(fit,data['original_maps'][0],data['fresh_maps'][0])
