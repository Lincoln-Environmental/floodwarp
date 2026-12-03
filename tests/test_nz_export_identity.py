"""Regression checks for private provider identity and modified NZ preparations."""

import pytest

from floodwarp.nz import dependency
from floodwarp.nz.export_identity import FILE_ROLES, export_manifest, review_export


def test_matching_version_with_different_provider_source_is_rejected(monkeypatch, tmp_path):
    def installed_version(name):
        return dependency.PACKAGE_VERSION

    def installed_package(name):
        from importlib.machinery import ModuleSpec

        return ModuleSpec(name=name, loader=None, origin=str(tmp_path / name / '__init__.py'))

    monkeypatch.setattr(dependency, 'version', installed_version)
    monkeypatch.setattr(dependency, 'find_spec', installed_package)
    with pytest.raises(ValueError, match='source differs'):
        dependency.verify_dependency()


@pytest.mark.parametrize('field', FILE_ROLES)
def test_review_rejects_changed_physical_export(tmp_path, field):
    path = tmp_path / 'field'
    path.write_bytes(b'original')
    config = {field: str(path), 'vertical_datum': 'NZVD2016'}
    plan = dict(config=config, model_hash='source', preparation_schema=2,
                export_manifest=export_manifest(config=config, model_hash='source'))
    assert review_export(plan=plan)['model_hash'] == 'source'
    path.write_bytes(b'modified')
    with pytest.raises(ValueError, match=FILE_ROLES[field]):
        review_export(plan=plan)
