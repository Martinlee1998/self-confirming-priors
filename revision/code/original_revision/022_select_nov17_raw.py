"""Copy raw world records into small supplementary archives; leave originals intact."""
import json
from pathlib import Path, PurePosixPath
import tarfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCES = {
    'dtc_r2': 'revision_neucom_20261117/experiments/dtc/r2_evidence.tar.gz',
    'snu': 'revision_neucom_20261117/experiments/dtc/snu_complete_evidence.tar.gz',
    'es_streams': 'revision_neucom_20261117/experiments/es_seeds/r2_cpu/es_seeds_final_raw_evidence.tar.gz',
}


def main():
    output = HERE / 'nov17_raw_inputs'
    output.mkdir(exist_ok=True)
    receipts = []
    for tag, relative in SOURCES.items():
        target = output / (tag + '.tar.gz')
        kept = []
        omitted = []
        with tarfile.open(ROOT / relative, 'r:gz') as source:
            with tarfile.open(target, 'x:gz', compresslevel=3) as selected:
                for member in source:
                    if not member.isfile():
                        continue
                    name = PurePosixPath(member.name)
                    if name.is_absolute() or '..' in name.parts:
                        raise ValueError('Unexpected source archive path')
                    if not (name.name.startswith('world_') and name.suffix == '.json'):
                        omitted.append(member.name)
                        continue
                    clean = tarfile.TarInfo(member.name)
                    clean.size = member.size
                    clean.mode = 0o644
                    with source.extractfile(member) as raw:
                        selected.addfile(clean, raw)
                    kept.append((member.name, member.size))
        if not kept:
            raise ValueError(f'No raw world records selected from {relative}')
        with tarfile.open(target, 'r:gz') as check:
            actual = [(member.name, member.size) for member in check if member.isfile()]
        if kept != actual:
            raise ValueError('Selected archive inventory differs')
        receipts.append({
            'original_archive': relative,
            'derived_archive': target.relative_to(ROOT).as_posix(),
            'package_archive_path': relative,
            'raw_members': len(kept),
            'raw_member_bytes': sum(size for _, size in kept),
            'archive_bytes': target.stat().st_size,
            'omitted_non_world_files': omitted,
            'raw_member_contents': 'Copied unchanged with the original member names',
            'original_archive_modified': False,
        })
    with (output / 'selection.json').open('x', encoding='utf-8') as handle:
        json.dump({'archives': receipts}, handle, indent=2)
        handle.write('\n')
    print(json.dumps([{key: row[key] for key in ('derived_archive', 'raw_members', 'archive_bytes')}
                      for row in receipts], indent=2))


if __name__ == '__main__':
    main()
