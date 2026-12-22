# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from datetime import UTC, datetime
import time
import types

import pytest

from domyn_swarm.backends.slurm.driver import SlurmDriver


def test_get_job_state_prefers_squeue(monkeypatch):
    """Returns live state from squeue when available."""
    cfg = types.SimpleNamespace(backend=None)
    driver = SlurmDriver(cfg)

    def _run(cmd, check=False, text=True, capture_output=True):
        """Return a RUNNING state for squeue."""
        if cmd[0] == "squeue":
            return types.SimpleNamespace(returncode=0, stdout="RUNNING\n")
        return types.SimpleNamespace(returncode=1, stdout="")

    monkeypatch.setattr("subprocess.run", _run)
    assert driver.get_job_state(1) == "RUNNING"


def test_get_job_state_falls_back_to_sacct(monkeypatch):
    """Uses sacct when squeue is empty."""
    cfg = types.SimpleNamespace(backend=None)
    driver = SlurmDriver(cfg)

    def _run(cmd, check=False, text=True, capture_output=True):
        """Return a FAILED state for sacct."""
        if cmd[0] == "squeue":
            return types.SimpleNamespace(returncode=0, stdout="")
        if cmd[0] == "sacct":
            return types.SimpleNamespace(returncode=0, stdout="FAILED\n")
        return types.SimpleNamespace(returncode=1, stdout="")

    monkeypatch.setattr("subprocess.run", _run)
    assert driver.get_job_state(2) == "FAILED"


def test_get_job_state_falls_back_to_scontrol(monkeypatch):
    """Uses scontrol when squeue and sacct are empty."""
    cfg = types.SimpleNamespace(backend=None)
    driver = SlurmDriver(cfg)

    def _run(cmd, check=False, text=True, capture_output=True):
        """Return a COMPLETED state from scontrol."""
        if cmd[0] == "squeue":
            return types.SimpleNamespace(returncode=0, stdout="")
        if cmd[0] == "sacct":
            return types.SimpleNamespace(returncode=0, stdout="")
        if cmd[0] == "scontrol":
            return types.SimpleNamespace(returncode=0, stdout="JobState=COMPLETED Reason=None")
        return types.SimpleNamespace(returncode=1, stdout="")

    monkeypatch.setattr("subprocess.run", _run)
    assert driver.get_job_state(3) == "COMPLETED"


def test_get_job_state_unknown_when_all_missing(monkeypatch):
    """Returns UNKNOWN when no command yields a state."""
    cfg = types.SimpleNamespace(backend=None)
    driver = SlurmDriver(cfg)

    def _run(cmd, check=False, text=True, capture_output=True):
        """Return empty output for all commands."""
        return types.SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr("subprocess.run", _run)
    assert driver.get_job_state(4) == "UNKNOWN"


@pytest.fixture
def rome_timezone():
    with pytest.MonkeyPatch.context() as tz_patch:
        tz_patch.setenv("TZ", "Europe/Rome")
        time.tzset()
        yield
    time.tzset()


def _squeue_prints(monkeypatch, stdout: str, returncode: int = 0) -> list:
    calls = []

    def _run(cmd, check=False, text=True, capture_output=True):
        calls.append(cmd)
        return types.SimpleNamespace(returncode=returncode, stdout=stdout)

    monkeypatch.setattr("subprocess.run", _run)
    return calls


def test_get_job_end_time_converts_local_to_utc(monkeypatch, rome_timezone):
    driver = SlurmDriver(types.SimpleNamespace(backend=None))
    calls = _squeue_prints(monkeypatch, "2026-12-24T10:00:00\n")

    assert driver.get_job_end_time(42) == datetime(2026, 12, 24, 9, 0, tzinfo=UTC)
    assert calls == [["squeue", "-j", "42", "-h", "-o", "%e"]]


@pytest.mark.parametrize("out", ["N/A", "Unknown", "", "garbage"])
def test_get_job_end_time_returns_none_when_unknown(monkeypatch, out):
    driver = SlurmDriver(types.SimpleNamespace(backend=None))
    _squeue_prints(monkeypatch, out)

    assert driver.get_job_end_time(42) is None


def test_get_job_end_time_returns_none_when_squeue_fails(monkeypatch):
    driver = SlurmDriver(types.SimpleNamespace(backend=None))

    def _run(*args, **kwargs):
        raise FileNotFoundError("squeue")

    monkeypatch.setattr("subprocess.run", _run)

    assert driver.get_job_end_time(42) is None


def test_get_job_end_time_returns_earliest_of_array_tasks(monkeypatch, rome_timezone):
    driver = SlurmDriver(types.SimpleNamespace(backend=None))
    _squeue_prints(monkeypatch, "2026-12-24T10:00:00\n2026-12-24T09:30:00\n")

    assert driver.get_job_end_time(42) == datetime(2026, 12, 24, 8, 30, tzinfo=UTC)


def test_get_job_end_time_skips_unparseable_lines(monkeypatch, rome_timezone):
    driver = SlurmDriver(types.SimpleNamespace(backend=None))
    _squeue_prints(monkeypatch, "N/A\n2026-12-24T10:00:00\n")

    assert driver.get_job_end_time(42) == datetime(2026, 12, 24, 9, 0, tzinfo=UTC)


def test_get_job_end_time_returns_none_on_nonzero_exit(monkeypatch):
    driver = SlurmDriver(types.SimpleNamespace(backend=None))
    _squeue_prints(monkeypatch, "2026-12-24T10:00:00\n", returncode=1)

    assert driver.get_job_end_time(42) is None
