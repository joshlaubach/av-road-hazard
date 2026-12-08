"""The Space start script refuses to run until the deployment picks demo mode or the real models."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

START = Path(__file__).resolve().parents[2] / "docker" / "space" / "start.sh"
SH = shutil.which("sh")


REFUSAL = "set USE_STUBS=1 (demo mode, no model is run) or USE_STUBS=0"


def _start(value: str | None, empty_dir: Path) -> subprocess.CompletedProcess[str]:
    """Run start.sh with an empty PATH, so it can never start a server or fetch weights."""
    env = {key: val for key, val in os.environ.items() if key not in {"USE_STUBS", "PATH"}}
    env["PATH"] = str(empty_dir)
    if value is not None:
        env["USE_STUBS"] = value
    return subprocess.run(
        [str(SH), str(START)], env=env, capture_output=True, text=True, timeout=30, check=False
    )


@pytest.mark.skipif(SH is None, reason="needs a POSIX sh")
@pytest.mark.parametrize("value", [None, "", "2", "true", "yes"])
def test_start_refuses_to_run_without_an_explicit_mode(value: str | None, tmp_path: Path) -> None:
    result = _start(value, tmp_path)
    assert result.returncode == 1
    assert REFUSAL in result.stderr


@pytest.mark.skipif(SH is None, reason="needs a POSIX sh")
@pytest.mark.parametrize("value", ["0", "1"])
def test_start_gets_past_the_check_with_an_explicit_mode(value: str, tmp_path: Path) -> None:
    # It still stops later, because nothing it would run is on the empty PATH.
    result = _start(value, tmp_path)
    assert REFUSAL not in result.stderr
