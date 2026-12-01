"""Copy the two existing, hash-locked weights into a fresh portable source tree."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

STAGE=Path(__file__).resolve().parent.parent


def main():
    p=argparse.ArgumentParser()
    p.add_argument('round2_archive',type=Path)
    a=p.parse_args()
    entries=json.loads((STAGE/'CHECKPOINT_DEPENDENCIES.json').read_bytes())
    assert len(entries)==2 and all(e['archive']==a.round2_archive.name for e in entries)
    with ZipFile(a.round2_archive) as z:
        for e in entries:
            dest=(STAGE/e['destination']).resolve()
            assert dest.is_relative_to(STAGE/'dependencies'/'round2'/'compute')
            data=z.read(e['member'])
            assert hashlib.sha256(data).hexdigest()==e['sha256']
            if dest.exists():
                assert dest.read_bytes()==data
            else:
                dest.parent.mkdir(parents=True,exist_ok=True)
                with dest.open('xb') as f:
                    f.write(data)
            print(dest.relative_to(STAGE).as_posix(),e['sha256'])


if __name__=='__main__':
    main()
