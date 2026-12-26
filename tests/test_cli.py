"""Installed commands and the analytical CPU control."""

from unittest.mock import patch

import pytest

from floodwarp import __main__ as cli
from floodwarp import __version__


def test_help_and_version(capsys):
    assert cli.main([]) == 0
    assert "check" in capsys.readouterr().out
    assert cli.main(["--help"]) == 0
    assert "ui" in capsys.readouterr().out
    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"FloodWarp {__version__}"


def test_invalid_arguments(capsys):
    assert cli.main(["check", "extra"]) == 2
    assert "Usage:" in capsys.readouterr().err


def test_check_closes_balance_without_writing_results(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["check"]) == 0
    assert "CPU check passed" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("field", ["rain", "storage_m3", "time_s", "residual_m3"])
def test_check_reports_bad_accounting(field, capsys):
    result = {"time_s": 100, "rain": 2, "storage_m3": 2, "residual_m3": 0}
    result[field] = float("nan")
    with patch.object(cli, "diagnostics", return_value=result):
        assert cli.main(["check"]) == 1
    captured = capsys.readouterr()
    assert field in captured.err
    assert "passed" not in captured.out


def test_check_detects_incorrect_depth(capsys):
    with patch.object(cli, "advance"):
        assert cli.main(["check"]) == 1
    assert "1 mm" in capsys.readouterr().err


def test_ui_command_reuses_module_launcher():
    with patch("floodwarp.ui.main") as launch:
        assert cli.main(["ui"]) == 0
    launch.assert_called_once_with()
