"""Identify the authorized FloodFM Data build without importing its GIS stack."""
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path

from floodwarp.nz.manifest import checksum


SOURCE_REVISION = '2232c79019fe71353c3f091ca7fa2aaa3bc1d5ea'
PACKAGE_VERSION = '0.2.0'
# Pinned source plus the audited hydraulic solver factory patch, stable patch-id
# d648397b2ee18b9e0964ad2c03702eeb8ac01a03. Hash all importable package sources.
SOURCE_SHA256 = 'd0ba8b208eb066d351db19582665c6c59a608b12837f0bb6d32873b6be5c4e82'
INSTALL = (
    'Install the optional FloodWarp NZ dependencies in this interpreter. Obtain the authorized '
    'FloodFM Data 0.2.0 wheel with the hydraulic solver factory patch from the private provider. '
    'Run python -m pip install --force-reinstall --no-deps /path/to/authorized.whl, then '
    'python -m pip install "floodwarp[ui,nz]".'
)


def verify_dependency():
    """Return the pinned private source revision or raise before accessing national data."""
    try:
        installed = version('floodfm-data')
    except PackageNotFoundError:
        installed = None
    if installed != PACKAGE_VERSION:
        raise ValueError(f'Expected floodfm-data {PACKAGE_VERSION}, found {installed}. {INSTALL}')
    sources = {}
    for package in ('floodfm_data', 'floodfm_terrain'):
        spec = find_spec(package)
        if spec is None or spec.origin is None:
            raise ValueError(f'Missing private package {package}. {INSTALL}')
        root = Path(spec.origin).parent
        for path in root.rglob('*.py'):
            sources[f'{package}/{path.relative_to(root).as_posix()}'] = checksum(path=path)
    receipt = ''.join(f'{sources[name]}  {name}\n' for name in sorted(sources))
    if sha256(receipt.encode()).hexdigest() != SOURCE_SHA256:
        raise ValueError(f'FloodFM Data source differs from audited revision {SOURCE_REVISION}. {INSTALL}')
    return SOURCE_REVISION
