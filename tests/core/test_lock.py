# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
import socket
import threading
import time
from types import SimpleNamespace

import pytest

from domyn_swarm.core.state import lock as lock_module
from domyn_swarm.core.state.lock import LockTimeoutError, deployment_lock


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("DOMYN_SWARM_HOME", str(tmp_path))
    return tmp_path


def _lock_file(home: Path, name: str = "svc") -> Path:
    return home / "locks" / f"{name}.lock"


def _breaker(home: Path) -> Path:
    return home / "locks" / "svc.lock.break"


def _write_lock(path: Path, *, pid: int, age_s: float = 0.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"pid": pid, "host": "other-host", "created": "2026-12-21T00:00:00+00:00"}
    path.write_text(json.dumps(payload))
    mtime = time.time() - age_s
    os.utime(path, (mtime, mtime))


def test_lock_writes_holder_and_removes_file_on_exit(home):
    with deployment_lock("svc"):
        holder = json.loads(_lock_file(home).read_text())
        assert holder["pid"] == os.getpid()
        assert holder["host"] == socket.gethostname()
        assert holder["created"]
    assert not _lock_file(home).exists()


def test_lock_name_is_sanitized(home):
    with deployment_lock("a/b c"):
        assert _lock_file(home, "a_b_c").exists()


def test_lock_is_exclusive():
    events: dict[str, float] = {}
    a_holding = threading.Event()

    def hold() -> None:
        with deployment_lock("svc", poll_s=0.05):
            events["a_enter"] = time.monotonic()
            a_holding.set()
            time.sleep(0.5)
            events["a_exit"] = time.monotonic()

    def wait() -> None:
        a_holding.wait()
        with deployment_lock("svc", poll_s=0.05):
            events["b_enter"] = time.monotonic()

    threads = [threading.Thread(target=hold), threading.Thread(target=wait)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert events["b_enter"] >= events["a_exit"]


def test_lock_times_out_naming_holder(home):
    _write_lock(_lock_file(home), pid=4242)

    with (
        pytest.raises(LockTimeoutError) as exc,
        deployment_lock("svc", timeout_s=0.2, poll_s=0.05),
    ):
        pass

    message = str(exc.value)
    assert "svc" in message
    assert "other-host" in message
    assert "4242" in message
    assert exc.value.holder is not None
    assert exc.value.holder["pid"] == 4242


def test_unreadable_lock_counts_as_held_until_stale(home):
    path = _lock_file(home)
    path.parent.mkdir(parents=True)
    path.write_text("")

    with (
        pytest.raises(LockTimeoutError) as exc,
        deployment_lock("svc", timeout_s=0.1, poll_s=0.02),
    ):
        pass
    assert exc.value.holder is None

    os.utime(path, (time.time() - 700, time.time() - 700))
    with deployment_lock("svc", timeout_s=0.1):
        pass


def test_stale_lock_is_replaced(home, monkeypatch):
    _write_lock(_lock_file(home), pid=4242, age_s=700)

    def no_wait(_):
        raise AssertionError("must not wait")

    monkeypatch.setattr(lock_module.time, "sleep", no_wait)
    with deployment_lock("svc", timeout_s=5):
        holder = json.loads(_lock_file(home).read_text())
        assert holder["pid"] == os.getpid()
    assert not _breaker(home).exists()


def test_fresh_breaker_blocks_stale_removal(home):
    _write_lock(_lock_file(home), pid=4242, age_s=700)
    _write_lock(_breaker(home), pid=1)

    with (
        pytest.raises(LockTimeoutError),
        deployment_lock("svc", timeout_s=0.2, poll_s=0.05),
    ):
        pytest.fail("the lock must not be taken")

    assert json.loads(_lock_file(home).read_text())["pid"] == 4242
    assert _breaker(home).exists()


def test_stale_breaker_is_removed_and_lock_broken(home):
    _write_lock(_lock_file(home), pid=4242, age_s=700)
    _write_lock(_breaker(home), pid=1, age_s=60)

    with deployment_lock("svc", timeout_s=1, poll_s=0.05):
        assert json.loads(_lock_file(home).read_text())["pid"] == os.getpid()
    assert not _breaker(home).exists()


def test_lock_replaced_under_breaker_is_not_removed(home, monkeypatch):
    path = _lock_file(home)
    _write_lock(path, pid=4242, age_s=700)
    real_stat = os.stat
    calls = 0

    def stat_with_changing_inode(target, *args, **kwargs):
        nonlocal calls
        st = real_stat(target, *args, **kwargs)
        if Path(target) != path:
            return st
        calls += 1
        if calls == 1:
            return st
        return SimpleNamespace(
            st_ino=st.st_ino + calls, st_mtime_ns=st.st_mtime_ns, st_mtime=st.st_mtime
        )

    monkeypatch.setattr(os, "stat", stat_with_changing_inode)

    with (
        pytest.raises(LockTimeoutError),
        deployment_lock("svc", timeout_s=0.2, poll_s=0.05),
    ):
        pytest.fail("the lock must not be taken")

    assert json.loads(path.read_text())["pid"] == 4242
    assert not _breaker(home).exists()


def test_failed_write_removes_the_empty_lock(home, monkeypatch):
    def failing_dump(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(lock_module.json, "dump", failing_dump)

    with pytest.raises(OSError, match="disk full"), deployment_lock("svc"):
        pass

    assert not _lock_file(home).exists()


def test_release_keeps_foreign_lock(home):
    path = _lock_file(home)
    with deployment_lock("svc"):
        _write_lock(path, pid=os.getpid() + 1)
    assert json.loads(path.read_text())["pid"] == os.getpid() + 1


def test_release_tolerates_missing_file(home):
    with deployment_lock("svc"):
        _lock_file(home).unlink()
