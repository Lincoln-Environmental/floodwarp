"""Versioned portable source identities and fail-closed package validation."""

import hashlib
import json
from pathlib import Path
import os
import tempfile


def checksum(*, path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def write_document(*, path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix='.tmp')
    try:
        with os.fdopen(fd=descriptor, mode='w') as stream:
            json.dump(obj=document, fp=stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(fd=stream.fileno())
        os.replace(src=temporary, dst=path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def resolve_asset(*, root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'Asset must be relative to the dataset root: {relative}')
    result = (root / path).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError('Dataset symlink escapes its root')
    return result


def load_manifest(*, root: Path, verify_checksums: bool = True) -> dict:
    root = Path(root).expanduser().resolve()
    if not (root / 'manifest.json').exists():
        from floodwarp.nz.national import national_manifest

        return national_manifest(root)
    document = json.loads((root / 'manifest.json').read_text())
    if document.get('schema_version') != 1 or document.get('status') != 'complete':
        raise ValueError('Dataset is incomplete or uses an unsupported manifest schema')
    required = {'terrain', 'coverage', 'routing', 'lucas', 'hirds', 'coast', 'offline_map'}
    records = document.get('assets', [])
    missing = required - {record['role'] for record in records}
    if missing:
        raise ValueError(f'Missing dataset roles: {sorted(missing)}')
    for record in records:
        path = resolve_asset(root=root, relative=record['path'])
        if not path.is_file() or path.stat().st_size != record['bytes']:
            raise ValueError(f'Missing or changed dataset asset: {path}')
        if verify_checksums and checksum(path=path) != record['sha256']:
            raise ValueError(f'Dataset checksum mismatch: {path}')
        if not record.get('source', {}).get('credit') or not record['source'].get('version'):
            raise ValueError(f'Missing source credit/version: {path}')
    if not document.get('vertical_datum') or not document.get('vertical_datum_evidence'):
        raise ValueError('Terrain vertical datum and evidence must be supplied')
    return document


def role_path(*, root: Path, manifest: dict, role: str) -> Path:
    matches = [record for record in manifest['assets'] if record['role'] == role]
    if len(matches) != 1:
        raise ValueError(f'Expected one {role} asset, found {len(matches)}')
    return resolve_asset(root=root, relative=matches[0]['path'])
