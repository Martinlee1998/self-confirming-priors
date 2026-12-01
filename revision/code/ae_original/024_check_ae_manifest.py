"""Check all files of a fresh A/E release extraction (Python standard library)."""
import hashlib
import json
from pathlib import Path, PurePosixPath


ROOT=Path(__file__).resolve().parent.parent


def main():
    source=ROOT/'MANIFEST.sha256'
    supplied={}
    for line in source.read_text(encoding='utf8').splitlines():
        hash_value,name=line.split('  ',1)
        path=PurePosixPath(name)
        assert len(hash_value)==64 and all(c in '0123456789abcdef' for c in hash_value)
        assert not path.is_absolute() and '..' not in path.parts and '\\' not in name
        folded=name.casefold()
        assert folded not in supplied
        supplied[folded]=name
        p=ROOT/path
        assert p.is_file() and not p.is_symlink()
        with p.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==hash_value,name
    files={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file() and p!=source}
    assert set(supplied.values())==files, 'Different file set: check a fresh extraction before adding outputs or weights'
    print(json.dumps(dict(verified=True,files_hashed=len(files),manifest='MANIFEST.sha256')))


if __name__=='__main__':
    main()
