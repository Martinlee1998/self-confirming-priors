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
    request = Request(release + asset['filename'], headers={'User-Agent': 'self-confirming-priors/1.4.0'})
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
    assets = json.loads((HERE / 'assets.json').read_text(encoding='utf8'))['assets']
    extra = json.loads((HERE / 'r2_assets.json').read_text(encoding='utf8'))['assets']
    replication = json.loads((HERE / 'replication_assets.json').read_text(encoding='utf8'))['assets']
    inventory = assets + extra + replication
    choices = {asset['id']: asset for asset in inventory}
    if len(choices) != len(inventory):
        raise ValueError('Archive IDs must be unique')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true', help='List archive IDs and sizes without downloading.')
    parser.add_argument('--asset', action='append', choices=sorted(choices), help='Download one ID; repeat for more.')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--all', action='store_true', help='All nine v1.2.0 archives, including historical comparisons.')
    group.add_argument('--r2', action='store_true', help='The v1.3.0 controller and record archives only.')
    group.add_argument('--replication', action='store_true', help='All six v1.4.0 archives only.')
    parser.add_argument('--dest', type=Path, default=HERE.parents[1] / 'release_assets')
    args = parser.parse_args()
    if (args.all or args.r2 or args.replication) and args.asset:
        parser.error('Do not combine --asset with a group option.')
    if args.list:
        for asset in inventory:
            print(f'{asset["id"]:20s} {asset["bytes"] / 1e6:7.1f} MB  {asset["filename"]}')
        print('Default: ae_corrected, b_corrected, bc_original, d_timeout (revision --suite all).')
        return
    selected = ([a['id'] for a in replication] if args.replication else [a['id'] for a in extra] if args.r2 else [a['id'] for a in assets]
                if args.all else list(dict.fromkeys(args.asset or CURRENT)))
    destination = args.dest.resolve()
    repository = HERE.parent.resolve()
    if destination == repository or destination.is_relative_to(repository):
        parser.error('Keep large archives outside the Git tree; use a sibling directory.')
    destination.mkdir(parents=True, exist_ok=True)
    try:
        for key in selected:
            tag = ('v1.4.0' if choices[key] in replication else
                   'v1.3.0' if choices[key] in extra else 'v1.2.0')
            release = RELEASE.replace('v1.2.0/', tag + '/')
            download(choices[key], destination, release)
    except (HTTPError, URLError, OSError, ValueError) as error:
        parser.exit(1, f'Download failed: {error}\n')


if __name__ == '__main__':
    main()
