# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import types

import pytest

from domyn_swarm.runtime import watchdog as watchdog_mod

PARENT_WITH_DESCENDANT = """
import subprocess, sys, time
grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
open(sys.argv[1], "w").write(str(grandchild.pid))
if "--exit" not in sys.argv:
    time.sleep(60)
"""

IGNORES_SIGTERM = """
import os, signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
open(sys.argv[1], "w").write(str(os.getpid()))
time.sleep(60)
"""

PARENT_WITH_STUBBORN_DESCENDANT = f"""
import subprocess, sys, time
subprocess.Popen([sys.executable, "-c", {IGNORES_SIGTERM!r}, sys.argv[1]])
time.sleep(60)
"""


def test_ensure_leading_slash():
    """Adds a leading slash when missing."""
    assert watchdog_mod._ensure_leading_slash("v1/health") == "/v1/health"
    assert watchdog_mod._ensure_leading_slash("/v1/health") == "/v1/health"


def test_classify_fail_reason_from_log():
    """Detects non-retryable placement group failures."""
    reason, retryable = watchdog_mod.classify_fail_reason_from_log(
        "Cannot provide a placement group"
    )
    assert reason == "ray_pg_insufficient_capacity"
    assert retryable is False


def test_build_fail_reason_includes_log_tail(tmp_path):
    """Includes exit info and log tail in failure reason."""
    log_path = tmp_path / "vllm.log"
    log_path.write_text("line1\nCannot provide a placement group\nline3\n")
    reason, retryable = watchdog_mod.build_fail_reason(
        exit_code=137,
        exit_signal=None,
        log_path=str(log_path),
        restart_attempt=1,
        max_restarts=3,
    )
    assert "exit_code=137" in reason
    assert "ray_pg_insufficient_capacity" in reason
    assert retryable is False


def test_should_restart_policies():
    """Honors restart policy and fatal exit code."""
    cfg = watchdog_mod.WatchdogConfig(restart_policy="never")
    assert watchdog_mod._should_restart(1, cfg, restart_count=0) is False
    cfg.restart_policy = "on-failure"
    assert watchdog_mod._should_restart(0, cfg, restart_count=0) is False
    assert watchdog_mod._should_restart(1, cfg, restart_count=0) is True
    assert watchdog_mod._should_restart(watchdog_mod.RAY_FATAL_EXIT_CODE, cfg, 0) is False


def test_ray_capacity_ok(monkeypatch):
    """Checks GPU and worker capacity from ray status output."""
    nodes = [
        {"state": "ALIVE", "resources_total": {"GPU": 2}},
        {"state": "ALIVE", "resources_total": {"GPU": 2}},
    ]
    cp = types.SimpleNamespace(returncode=0, stdout=json.dumps(nodes))
    monkeypatch.setattr(watchdog_mod, "_run_cmd", lambda *args, **kwargs: cp)
    assert watchdog_mod._ray_capacity_ok([], expected_tp=2, expected_workers=2) is True
    assert watchdog_mod._ray_capacity_ok([], expected_tp=8, expected_workers=2) is False


def test_probe_and_update_marks_running(monkeypatch):
    """Marks running when HTTP is ready and ray is disabled."""
    cfg = watchdog_mod.WatchdogConfig()
    cfg.ray.enabled = False
    meta = watchdog_mod.ReplicaMeta(swarm_id="s", replica_id=0, node="n", port=1)
    monkeypatch.setattr(watchdog_mod, "_check_http", lambda *args, **kwargs: True)
    monkeypatch.setattr(watchdog_mod, "send_status", lambda *args, **kwargs: None)

    _http_failures, _http_ok_since, _ray_ok_since, _last_ray_probe, state, ready = (
        watchdog_mod._probe_and_update(
            "localhost:1",
            meta,
            cfg,
            pid=1,
            http_failures=0,
            http_ok_since=None,
            ray_ok_since=None,
            last_ray_probe=0.0,
            ray_prefix=[],
        )
    )
    assert state == watchdog_mod.ReplicaState.RUNNING
    assert ready is True


# ---------------------------
# restart backoff
# ---------------------------


def test_restart_backoff_grows_exponentially():
    """Repeated restarts back off instead of hammering the scheduler at a fixed rate."""
    cfg = watchdog_mod.WatchdogConfig(restart_backoff_initial=5.0, restart_backoff_max=60.0)

    delays = [watchdog_mod._restart_backoff_delay(cfg, attempt) for attempt in range(1, 5)]

    assert delays == [5.0, 10.0, 20.0, 40.0]


def test_restart_backoff_is_capped_by_the_configured_ceiling():
    """`restart_backoff_max` is the documented upper bound, so it must bind."""
    cfg = watchdog_mod.WatchdogConfig(restart_backoff_initial=5.0, restart_backoff_max=30.0)

    delays = [watchdog_mod._restart_backoff_delay(cfg, attempt) for attempt in range(1, 6)]

    assert delays == [5.0, 10.0, 20.0, 30.0, 30.0]


# ---------------------------
# log level
# ---------------------------


def test_log_level_suppresses_lower_severity_diagnostics(caplog):
    """`watchdog.log_level: warning` must actually quieten the watchdog."""
    watchdog_mod._configure_logging("warning")

    with caplog.at_level(logging.DEBUG, logger=watchdog_mod.logger.name):
        watchdog_mod.logger.debug("a debug line")
        watchdog_mod.logger.info("an info line")
        watchdog_mod.logger.warning("a warning line")

    assert watchdog_mod.logger.level == logging.WARNING
    assert not watchdog_mod.logger.isEnabledFor(logging.INFO)
    assert watchdog_mod.logger.isEnabledFor(logging.WARNING)


def test_debug_level_lets_everything_through():
    """Raising verbosity is the documented way to debug a stuck replica."""
    watchdog_mod._configure_logging("debug")

    assert watchdog_mod.logger.isEnabledFor(logging.DEBUG)


def test_unknown_log_level_falls_back_to_info():
    """A bad value must not silence the watchdog entirely."""
    watchdog_mod._configure_logging("not-a-level")

    assert watchdog_mod.logger.level == logging.INFO


def test_logging_goes_to_stderr_only():
    """Watchdog output must land in the same captured stream as the child process."""
    watchdog_mod._configure_logging("info")

    handlers = watchdog_mod.logger.handlers
    assert handlers, "the watchdog configures its own handler; it has no root config"
    assert all(h.stream is sys.stderr for h in handlers)
    assert watchdog_mod.logger.propagate is False


def test_configure_logging_is_idempotent():
    """Re-configuring must not stack duplicate handlers."""
    watchdog_mod._configure_logging("info")
    watchdog_mod._configure_logging("debug")

    assert len(watchdog_mod.logger.handlers) == 1


def test_replica_exit_summary_bypasses_logging(capsys):
    """The summary line is parsed by callers, so it carries no prefix and is never filtered."""
    watchdog_mod._configure_logging("error")

    watchdog_mod._emit_exit_summary(0, {"exit_code": 0})

    err = capsys.readouterr().err
    assert err.strip() == 'watchdog[0]: {"exit_code":0}'


def _is_running(pid: int) -> bool:
    """True if ``pid`` exists and is not a zombie."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def _wait_for(path: Path, timeout: float = 10.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists() and path.read_text():
            return path.read_text()
        time.sleep(0.05)
    raise TimeoutError(path)


def _wait_until_stopped(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _is_running(pid):
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def spawn_process_group_child(monkeypatch):
    if sys.platform != "linux":
        pytest.skip("reads /proc")
    monkeypatch.setattr(watchdog_mod, "_mark_state", lambda *args, **kwargs: None)
    children = []

    def _spawn(script: str, out: Path, *args: str) -> subprocess.Popen:
        child, _ = watchdog_mod._spawn_child_and_mark_running(
            "unused:0",
            watchdog_mod.ReplicaMeta(swarm_id="sw", replica_id=0, node="localhost", port=0),
            watchdog_mod.WatchdogConfig(),
            [sys.executable, "-c", script, str(out), *args],
        )
        children.append(child)
        return child

    yield _spawn
    for child in children:
        watchdog_mod._signal_process_group(child.pid, signal.SIGKILL)
        child.wait()


def test_child_leads_its_own_process_group(spawn_process_group_child, tmp_path):
    child = spawn_process_group_child(PARENT_WITH_DESCENDANT, tmp_path / "pid")
    grandchild = int(_wait_for(tmp_path / "pid"))

    assert os.getpgid(child.pid) == child.pid
    assert os.getpgid(grandchild) == child.pid
    assert os.getpgid(child.pid) != os.getpgid(0)


def test_stop_reaches_descendants_of_a_child_that_died(spawn_process_group_child, tmp_path):
    child = spawn_process_group_child(PARENT_WITH_DESCENDANT, tmp_path / "pid")
    grandchild = int(_wait_for(tmp_path / "pid"))
    os.kill(child.pid, signal.SIGKILL)
    child.wait()
    assert _is_running(grandchild)

    watchdog_mod._stop_process_group(child, grace_seconds=5)

    assert _wait_until_stopped(grandchild)


def test_monitor_stops_descendants_after_child_exits(
    spawn_process_group_child, tmp_path, monkeypatch
):
    child = spawn_process_group_child(PARENT_WITH_DESCENDANT, tmp_path / "pid", "--exit")
    grandchild = int(_wait_for(tmp_path / "pid"))
    assert child.wait(timeout=5) == 0
    assert _is_running(grandchild)
    monkeypatch.setattr(watchdog_mod, "_check_http", lambda *args: False)

    watchdog_mod._monitor_child_loop(
        collector_address="unused:0",
        meta=watchdog_mod.ReplicaMeta(swarm_id="sw", replica_id=0, node="localhost", port=0),
        cfg=watchdog_mod.WatchdogConfig(kill_grace_seconds=5),
        child=child,
        pid=child.pid,
        stop_flag={},
        ray_prefix=[],
        restart_count=0,
        log_dir=tmp_path,
    )

    assert not _is_running(grandchild)


def test_stop_waits_for_descendant_after_sigkill(spawn_process_group_child, tmp_path, monkeypatch):
    child = spawn_process_group_child(PARENT_WITH_STUBBORN_DESCENDANT, tmp_path / "pid")
    grandchild = int(_wait_for(tmp_path / "pid"))
    send_signal = watchdog_mod._signal_process_group
    signals = []

    def record_signal(pgid: int, sig: int) -> bool:
        signals.append(sig)
        return send_signal(pgid, sig)

    monkeypatch.setattr(watchdog_mod, "_signal_process_group", record_signal)

    watchdog_mod._stop_process_group(child, grace_seconds=0.5)

    assert 0 in signals[signals.index(signal.SIGKILL) + 1 :]
    assert not _is_running(grandchild)


def test_stop_escalates_to_sigkill_after_the_grace_period(spawn_process_group_child, tmp_path):
    child = spawn_process_group_child(IGNORES_SIGTERM, tmp_path / "ready")
    _wait_for(tmp_path / "ready")

    started = time.monotonic()
    watchdog_mod._stop_process_group(child, grace_seconds=0.5)

    assert child.returncode == -signal.SIGKILL
    assert time.monotonic() - started < 5


def test_stop_returns_once_the_group_is_gone(spawn_process_group_child, tmp_path):
    child = spawn_process_group_child(PARENT_WITH_DESCENDANT, tmp_path / "pid")
    grandchild = int(_wait_for(tmp_path / "pid"))

    started = time.monotonic()
    watchdog_mod._stop_process_group(child, grace_seconds=30)

    assert child.returncode == -signal.SIGTERM
    assert _wait_until_stopped(grandchild)
    assert time.monotonic() - started < 5
