"""Bind a prepared source model to the physical files and settings exported for FloodWarp."""
import hashlib
import json
from pathlib import Path

from floodwarp.nz.manifest import checksum


# Config field to prepare_run's identity for the decoded input.
FILE_ROLES = {
    'dem': 'dem', 'domain': 'domain', 'rainfall_csv': 'rainfall', 'multiplier': 'multiplier',
    'roughness_map': 'roughness', 'infiltration_map': 'infiltration',
    'infiltration_f0_map': 'infiltration_f0', 'infiltration_fd_map': 'infiltration_fd',
    'infiltration_k_map': 'infiltration_conductivity', 'boundary_csv': 'boundary_csv',
    'boundary_series_json': 'boundary_series_json', 'culverts_json': 'culverts_json',
}
RUN_SETTINGS = {
    'output_parent', 'duration_s', 'interval_s', 'checkpoint_interval_s', 'animation_interval_s',
    'record_frames', 'device', 'solver_method', 'cfl_depth_bound', 'cfl_trace_revision',
    'bed_reconstruction', 'numerical_profile',
}


def export_manifest(*, config, model_hash):
    """Hash actual exported files and physical options independently of their location."""
    files = {}
    for field, role in FILE_ROLES.items():
        if config.get(field):
            path = Path(config[field])
            if not path.is_file():
                raise ValueError(f'Missing NZ preparation input {role}: {path}')
            files[role] = checksum(path=path)
    settings = {name: value for name, value in config.items()
                if name not in FILE_ROLES and name not in RUN_SETTINGS}
    manifest = dict(schema=1, source_model_hash=model_hash, files=files, physical_settings=settings)
    encoded = json.dumps(manifest, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return dict(manifest, sha256=hashlib.sha256(encoded).hexdigest())


def review_export(*, plan):
    """Check the export receipt, preserving historical source IDs only as unverified claims."""
    if 'export_manifest' not in plan and 'preparation_schema' not in plan:
        return dict(provenance_status='Legacy preparation — original exported inputs unverified',
                    historical_model_hash=plan['model_hash'])
    if plan.get('preparation_schema') != 2 or not isinstance(plan.get('export_manifest'), dict):
        raise ValueError('Missing or incompatible NZ preparation export manifest')
    expected = plan['export_manifest']
    actual = export_manifest(config=plan['config'], model_hash=plan['model_hash'])
    if actual != expected:
        changed = sorted(role for role in actual['files'].keys() | expected.get('files', {}).keys()
                         if actual['files'].get(role) != expected.get('files', {}).get(role))
        raise ValueError('NZ preparation changed since export: ' + (', '.join(changed) or 'model identity or physical settings'))
    return dict(provenance_status='Verified prepared inputs (SHA-256)', model_hash=plan['model_hash'],
                export_manifest=actual, prepared_export_sha256=actual['sha256'])
