# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""Per-base-name deployment lock.

The lock is a file created with ``O_CREAT | O_EXCL`` because the state
directory can sit on NFS, where SQLite locks and ``flock`` are not reliable.

A lock older than ``stale_after_s`` is removed by one process at a time,
serialized by a second ``O_EXCL`` file named ``<lock>.break``. Two limits
remain. A holder that keeps the lock longer than ``stale_after_s`` loses
exclusion. Staleness compares the file server's modification time with the
local clock, so clock skew larger than ``stale_after_s`` breaks exclusion. The
lock is meant for seconds of work: lookup, submission, and persistence.
"""

from collections.abc import Iterator
import contextlib
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import re
import socket
import time

from domyn_swarm.config.settings import get_settings
from domyn_swarm.exceptions import DomynSwarmError


class LockTimeoutError(DomynSwarmError):
    """The deployment lock stayed held until the timeout."""

    def __init__(self, base_name: str, holder: dict | None):
        """Build the message from the holder record, when it is readable."""
        self.base_name = base_name
        self.holder = holder
        message = f"Timed out waiting for the deployment lock on '{base_name}'"
        if holder:
            message += (
                f" held by PID {holder.get('pid')} on host {holder.get('host')}"
                f" since {holder.get('created')}"
            )
        super().__init__(message)


def _lock_path(base_name: str) -> Path:
    name = re.sub(r"[^A-Za-z0-9._-]", "_", base_name)
    return get_settings().home / "locks" / f"{name}.lock"


def _read_holder(path: Path) -> dict | None:
    try:
        holder = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return holder if isinstance(holder, dict) else None


def _try_create(path: Path) -> bool:
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    holder = {
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "created": datetime.now(UTC).isoformat(),
    }
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(holder, f)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return True


def _is_older_than(path: Path, age_s: float) -> bool:
    try:
        return time.time() - path.stat().st_mtime > age_s
    except FileNotFoundError:
        return False


def _stale_stamp(path: Path, stale_after_s: float) -> tuple[int, int] | None:
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    if time.time() - st.st_mtime <= stale_after_s:
        return None
    return st.st_ino, st.st_mtime_ns


def _take_breaker(breaker: Path, break_stale_s: float) -> bool:
    for _ in range(2):
        try:
            os.close(os.open(breaker, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            if not _is_older_than(breaker, break_stale_s):
                return False
            breaker.unlink(missing_ok=True)
        else:
            return True
    return False


def _break_stale(
    path: Path, stamp: tuple[int, int], stale_after_s: float, break_stale_s: float
) -> bool:
    """Remove the lock if it is still the stale file that was observed.

    Returns:
        Whether the lock file was removed.
    """
    breaker = path.with_name(f"{path.name}.break")
    if not _take_breaker(breaker, break_stale_s):
        return False
    try:
        try:
            st = os.stat(path)
        except FileNotFoundError:
            return False
        if (st.st_ino, st.st_mtime_ns) != stamp or time.time() - st.st_mtime <= stale_after_s:
            return False
        path.unlink(missing_ok=True)
        return True
    finally:
        breaker.unlink(missing_ok=True)


def _release(path: Path) -> None:
    holder = _read_holder(path)
    if not holder:
        return
    if holder.get("pid") == os.getpid() and holder.get("host") == socket.gethostname():
        with contextlib.suppress(OSError):
            path.unlink()


@contextlib.contextmanager
def deployment_lock(
    base_name: str,
    *,
    timeout_s: float = 300.0,
    stale_after_s: float = 600.0,
    poll_s: float = 1.0,
    break_stale_s: float = 30.0,
) -> Iterator[None]:
    """Hold the exclusive deployment lock for a base name.

    The lock file lives at ``<home>/locks/<base_name>.lock``. A lock file whose
    modification time is older than ``stale_after_s`` is treated as abandoned
    and replaced. A file with unreadable content counts as held until it is
    stale. On exit the file is removed only if it still names this process.

    Args:
        base_name: Deployment base name. Characters outside ``[A-Za-z0-9._-]``
            are replaced with ``_`` in the file name.
        timeout_s: Seconds to wait for the lock.
        stale_after_s: Age in seconds after which a lock is abandoned.
        poll_s: Seconds between acquisition attempts.
        break_stale_s: Age in seconds after which a ``.break`` file is
            abandoned.

    Raises:
        LockTimeoutError: If the lock is still held after ``timeout_s``.
    """
    path = _lock_path(base_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_s
    while not _try_create(path):
        stamp = _stale_stamp(path, stale_after_s)
        if stamp and _break_stale(path, stamp, stale_after_s, break_stale_s):
            continue
        if time.monotonic() >= deadline:
            raise LockTimeoutError(base_name, _read_holder(path))
        time.sleep(poll_s)
    try:
        yield
    finally:
        _release(path)
