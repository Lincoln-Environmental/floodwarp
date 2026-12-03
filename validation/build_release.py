"""Build distributions from a clean committed source export with revision stamp."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tomllib
from tempfile import TemporaryFile


def git_output(*, root, arguments):
    """Read a Git value from the candidate.

    :param root: Release worktree.
    :param arguments: Git command and options.
    """
    return subprocess.run(args=['git', '-C', str(root), *arguments], capture_output=True,
        text=True, check=True).stdout.strip()


def build_candidate(*, root, output):
    """Build and checksum the sdist and its wheel from the same committed export.

    :param root: Clean release worktree.
    :param output: New directory for staging, distributions and checksums.
    """
    if git_output(root=root, arguments=['status', '--porcelain', '--untracked-files=all']):
        raise ValueError('Build from a clean candidate worktree, including tracked release documentation')
    commit = git_output(root=root, arguments=['rev-parse', 'HEAD'])
    if output.exists():
        raise ValueError('Choose a fresh artifact directory; do not overwrite previous release artifacts')
    output.mkdir(parents=True)
    source = output / 'source'
    source.mkdir()
    # Git supplies committed bytes. Setuptools applies MANIFEST.in to the export.
    paths = ('src', 'docs', 'pyproject.toml', 'MANIFEST.in', 'README.md', 'CHANGELOG.md',
             'CONTRIBUTING.md', 'CITATION.cff', 'COPYRIGHT', 'DISCLAIMER.md', 'LICENSE', 'THIRD_PARTY_NOTICES.md')
    with TemporaryFile() as archive:
        subprocess.run(args=['git', '-C', str(root), 'archive', '--format=tar', commit, '--', *paths],
                       stdout=archive, check=True)
        archive.seek(0)
        with tarfile.open(fileobj=archive, mode='r:') as bundle:
            bundle.extractall(path=source, filter='data')
    stamp = dict(commit=commit, source='git archive of committed candidate', tracked_changes=False)
    (source/'src/floodwarp/_build_info.json').write_text(json.dumps(stamp, indent=2)+'\n')
    subprocess.run(args=[sys.executable, '-m', 'build', '--outdir', str(output/'dist'), str(source)], check=True)
    artifacts = []
    for path in sorted((output/'dist').iterdir()):
        artifacts.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size))
    record = dict(commit=commit, artifacts=artifacts, stamp=stamp)
    (output/'build.json').write_text(json.dumps(record, indent=2)+'\n')
    (output/'SHA256SUMS').write_text(''.join(item['sha256']+'  '+Path(item['path']).name+'\n' for item in artifacts))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    root = Path.cwd()
    version = tomllib.loads((root / 'pyproject.toml').read_text())['project']['version']
    output = root / 'outputs' / 'release' / f'v{version}'
    build_candidate(root=root, output=output)
