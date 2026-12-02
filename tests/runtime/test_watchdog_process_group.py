# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""The watchdog stops the child's descendants too, not only the child.

An inference server such as vLLM runs its engine in a separate process. When the server
dies, or the watchdog stops only the server, the engine survives and keeps the GPU memory
that a restarted server needs. These tests use real processes.
"""

import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from domyn_swarm.runtime import watchdog as watchdog_mod

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")

# Starts a descendant that outlives it, writes the descendant's pid, then sleeps.
PARENT_WITH_DESCENDANT = """
import subprocess, sys, time
grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
open(sys.argv[1], "w").write(str(grandchild.pid))
time.sleep(60)
"""

IGNORES_SIGTERM = """
import signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
open(sys.argv[1], "w").write("ready")
time.sleep(60)
"""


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
def spawn(monkeypatch):
    """Spawn a child as the watchdog does, without a collector."""
    monkeypatch.setattr(watchdog_mod, "_mark_state", lambda *args, **kwargs: None)
    children = []

    def _spawn(script: str, out: Path) -> subprocess.Popen:
        child, _ = watchdog_mod._spawn_child_and_mark_running(
            "unused:0",
            watchdog_mod.ReplicaMeta(swarm_id="sw", replica_id=0, node="localhost", port=0),
            watchdog_mod.WatchdogConfig(),
            [sys.executable, "-c", script, str(out)],
        )
        children.append(child)
        return child

    yield _spawn
    for child in children:
        watchdog_mod._signal_process_group(child.pid, signal.SIGKILL)
        child.wait()


def test_child_leads_its_own_process_group(spawn, tmp_path):
    child = spawn(PARENT_WITH_DESCENDANT, tmp_path / "pid")
    grandchild = int(_wait_for(tmp_path / "pid"))

    assert os.getpgid(child.pid) == child.pid
    assert os.getpgid(grandchild) == child.pid
    assert os.getpgid(child.pid) != os.getpgid(0)


def test_stop_reaches_descendants_of_a_child_that_died(spawn, tmp_path):
    child = spawn(PARENT_WITH_DESCENDANT, tmp_path / "pid")
    grandchild = int(_wait_for(tmp_path / "pid"))
    os.kill(child.pid, signal.SIGKILL)
    child.wait()
    assert _is_running(grandchild)

    watchdog_mod._stop_process_group(child, grace_seconds=5)

    assert _wait_until_stopped(grandchild)


def test_stop_escalates_to_sigkill_after_the_grace_period(spawn, tmp_path):
    child = spawn(IGNORES_SIGTERM, tmp_path / "ready")
    _wait_for(tmp_path / "ready")

    started = time.monotonic()
    watchdog_mod._stop_process_group(child, grace_seconds=0.5)

    assert child.returncode == -signal.SIGKILL
    assert time.monotonic() - started < 5


def test_stop_returns_once_the_group_is_gone(spawn, tmp_path):
    child = spawn(PARENT_WITH_DESCENDANT, tmp_path / "pid")
    grandchild = int(_wait_for(tmp_path / "pid"))

    started = time.monotonic()
    watchdog_mod._stop_process_group(child, grace_seconds=30)

    assert child.returncode == -signal.SIGTERM
    assert _wait_until_stopped(grandchild)
    assert time.monotonic() - started < 5
