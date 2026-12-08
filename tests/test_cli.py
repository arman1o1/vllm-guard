from __future__ import annotations

import pytest

from gateway.cli import main


def test_cli_check_config_succeeds(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["check-config", "--config", "config.yaml"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Config valid:" in out
    assert "http://localhost:8000" in out


def test_cli_check_config_missing_file_errors() -> None:
    with pytest.raises(FileNotFoundError):
        main(["check-config", "--config", "nonexistent-config.yaml"])
