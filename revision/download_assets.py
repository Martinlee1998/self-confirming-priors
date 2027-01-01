"""Download selected evidence archives and check their recorded digests."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
RELEASE = 'https://github.com/Martinlee1998/self-confirming-priors/releases/download/v1.2.0/'
CURRENT = ('ae_corrected', 'b_corrected', 'bc_original', 'd_timeout')
GROUPS = {
    'all': ('v1.2.0', 'assets.json'),
    'r2': ('v1.3.0', 'r2_assets.json'),
    'replication': ('v1.4.0', 'replication_assets.json'),
    'interventions': ('v1.5.0', 'intervention_assets.json'),
}


def verify(path, asset):
    if path.stat().st_size != asset['bytes']:
        raise ValueError(f'{path.name}: size differs from the archive inventory')
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != asset['sha256']:
        raise ValueError(f'{path.name}: SHA256 differs from the archive inventory')


def download(asset, destination, release=RELEASE):
    target = destination / asset['filename']
    if target.exists():
        verify(target, asset)
        print(f'Already verified: {target.name}', flush=True)
        return
    partial = target.with_name(target.name + '.part')
    if partial.exists():
        raise FileExistsError(f'Incomplete download exists: {partial}. Move or remove it before retrying.')
    request = Request(release + asset['filename'], headers={'User-Agent': 'self-confirming-priors/1.5.0'})
    print(f'Downloading {target.name} ({asset["bytes"] / 1e6:.1f} MB)', flush=True)
    try:
        with urlopen(request, timeout=60) as response, partial.open('xb') as output:
            for chunk in iter(lambda: response.read(1024 * 1024), b''):
                output.write(chunk)
        verify(partial, asset)
        if target.exists():
            raise FileExistsError(f'Destination appeared during download: {target}')
        partial.rename(target)
    except BaseException:
        if partial.exists():
            print(f'Partial file retained at {partial}; it has not been accepted as a verified archive.', file=sys.stderr)
        raise
    print(f'Verified: {target.name}', flush=True)


def main():
    choices, groups = {}, {}
    for name, (tag, filename) in GROUPS.items():
        manifest = json.loads((HERE / filename).read_text(encoding='utf8'))
        if manifest.get('tag', tag) != tag:
            raise ValueError(f'Expected {tag} in {filename}')
        groups[name] = []
        for asset in manifest['assets']:
            key = asset['id']
            if key in choices:
                raise ValueError('Archive IDs must be unique')
            choices[key] = (asset, tag)
            groups[name].append(key)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true', help='List archive IDs and sizes without downloading.')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--asset', action='append', choices=sorted(choices), help='Download one ID; repeat for more.')
    for name, (tag, _) in GROUPS.items():
        group.add_argument('--' + name, dest='group', action='store_const', const=name,
                           help=f'All {len(groups[name])} archives from {tag} only.')
    parser.add_argument('--dest', type=Path, default=HERE.parents[1] / 'release_assets')
    args = parser.parse_args()
    if args.list:
        for asset, _ in choices.values():
            print(f'{asset["id"]:20s} {asset["bytes"] / 1e6:7.1f} MB  {asset["filename"]}')
        print('Default: ae_corrected, b_corrected, bc_original, d_timeout (revision --suite all).')
        return
    selected = groups[args.group] if args.group else dict.fromkeys(args.asset or CURRENT)
    destination = args.dest.resolve()
    repository = HERE.parent.resolve()
    if destination == repository or destination.is_relative_to(repository):
        parser.error('Keep large archives outside the Git tree; use a sibling directory.')
    destination.mkdir(parents=True, exist_ok=True)
    try:
        for key in selected:
            asset, tag = choices[key]
            release = RELEASE.replace('v1.2.0/', tag + '/')
            download(asset, destination, release)
    except (HTTPError, URLError, OSError, ValueError) as error:
        parser.exit(1, f'Download failed: {error}\n')


if __name__ == '__main__':
    main()
