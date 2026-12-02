#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""
Simple stdlib-only watchdog for a single vLLM replica.

Responsibilities:
- Spawn vllm serve (or any child command) and monitor it.
- Periodically:
  * Check HTTP readiness / liveness.
  * Optionally probe Ray cluster via CLI (Ray-aware mode).
  * Report status to Domyn-Swarm collector over TCP.
- Automatically restart the child on crash according to a restart policy.

Intended usage (from Slurm sbatch/srun):

  srun ... bash -lc '
    python -m domyn_swarm.runtime.watchdog \
      --collector-address "$DSWARM_COLLECTOR_HOST:$DSWARM_COLLECTOR_PORT" \
      --swarm-id "$DSWARM_SWARM_ID" \
      --replica-id "$DSWARM_REPLICA_ID" \
      --node "$DSWARM_NODE" \
      --port "$DSWARM_PORT" \
      --agent-version "$DSWARM_AGENT_VERSION" \
      --restart-policy on-failure \
      --ray-enabled 0 \
      -- http child args... vllm serve ... \
  '

In Ray-aware mode, you pass a --ray-exec-prefix that prefixes Ray CLI calls and
(optionally) the vLLM child process, e.g.:

  --ray-enabled 1 \
  --ray-expected-tp 8 \
  --ray-timeout 120 \
  --ray-grace 10 \
  --ray-exec-prefix singularity exec instance://ray_head \
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, field
import enum
from http.client import BadStatusLine
import json
import logging
import os
from pathlib import Path
import random
import signal
import socket
import subprocess
import sys
import time
from urllib import error as urlerror, request

MAX_REASON_LEN = 2048

REPLICA_STATUS_TABLE = "replica_status"

RAY_FATAL_EXIT_CODE = 190


class ReplicaState(str, enum.Enum):
    STARTING = "starting"
    RUNNING = "running"
    UNHEALTHY = "unhealthy"
    EXITED = "exited"
    FAILED = "failed"
    RESTARTING = "restarting"


@dataclass
class WatchdogRayConfig:
    enabled: bool = False
    expected_tp: int | None = None  # None => don't gate on GPU capacity
    expected_workers: int | None = None  # None => don't gate on worker count
    probe_timeout_s: float = 120.0
    status_grace_s: float = 10.0
    probe_interval_s: float = 30.0  # how often to check Ray once child is running


@dataclass
class WatchdogConfig:
    """Runtime mirror of `domyn_swarm.config.watchdog.WatchdogConfig`.

    Kept as a separate stdlib dataclass because this module runs inside the vLLM
    container, where neither pydantic nor `domyn_swarm` is importable. Field names
    and defaults must stay identical to the YAML schema so an option that fails to
    reach the process falls back to the documented value --
    `tests/runtime/test_watchdog_config_parity.py` enforces that.

    `host`, `port`, `agent_version` and `unhealthy_http_failures` have no YAML
    counterpart: they are injected per replica at launch.
    """

    host: str = "127.0.0.1"
    port: int = 8000
    http_path: str = "/health"
    http_timeout: float = 2.0
    probe_interval: float = 30.0
    unhealthy_http_failures: int = 3
    # How long to allow UNHEALTHY before forcing a restart.
    unhealthy_restart_after: float = 120.0

    kill_grace_seconds: float = 10.0

    restart_policy: str = "on-failure"  # "always" | "on-failure" | "never"
    restart_backoff_initial: float = 5.0
    restart_backoff_max: float = 60.0  # ceiling for the exponential backoff
    max_restarts: int | None = 3

    readiness_timeout: float = 600.0  # seconds to wait for initial readiness

    agent_version: str = "unknown"
    log_level: str = "info"

    ray: WatchdogRayConfig = field(default_factory=WatchdogRayConfig)

    def http_url(self) -> str:
        return f"http://{self.host}:{self.port}{self.http_path}"


# This module is bind-mounted into the vLLM container and run by that container's
# interpreter, so it must stay standard-library only -- no `domyn_swarm` imports,
# and in particular not the repo's Rich-based `helpers.logger`.
logger = logging.getLogger("domyn_swarm.watchdog")

_LOG_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
}


def _configure_logging(level: str) -> None:
    """Send the watchdog's diagnostics to stderr at the requested verbosity.

    Diagnostics go to stderr so they land in the same captured stream as the child
    vLLM process. The handler is attached to this module's logger rather than the
    root logger, and propagation is disabled, so importing this module never
    reconfigures logging for a host process.

    Idempotent: re-configuring replaces the handler instead of stacking another.

    Args:
        level: One of ``debug``, ``info``, ``warning`` or ``error``. Unknown values
            fall back to ``info`` -- a bad value must not silence the watchdog.
    """
    logger.setLevel(_LOG_LEVELS.get(level, logging.INFO))
    logger.propagate = False
    for stale in list(logger.handlers):
        logger.removeHandler(stale)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("watchdog %(levelname)s: %(message)s"))
    logger.addHandler(handler)


def _emit_exit_summary(replica_id: int | str, exit_status: dict) -> None:
    """Write the replica exit summary straight to stderr.

    Deliberately not routed through :data:`logger`: this line is parsed by callers
    looking for ``watchdog[<id>]: {...}``, so it must carry no level prefix and must
    never be filtered out by a raised log level.

    Args:
        replica_id: Replica identifier used in the line prefix.
        exit_status: JSON-serialisable summary of how the child exited.
    """
    print(
        f"watchdog[{replica_id}]: {json.dumps(exit_status, separators=(',', ':'))}",
        file=sys.stderr,
    )


def _ensure_leading_slash(path: str) -> str:
    return path if path.startswith("/") else f"/{path}"


def _send_status_once(collector_address: str, payload: dict) -> bool:
    """
    Try to send a single status update.

    Returns True on success, False on failure.
    """
    host, port_str = collector_address.split(":")
    try:
        with socket.create_connection((host, int(port_str)), timeout=1.0) as sock:
            line = json.dumps(payload, separators=(",", ":")) + "\n"
            sock.sendall(line.encode("utf-8"))
        return True
    except OSError as e:
        # log & continue; status reporting must not kill watchdog
        logger.error("watchdog[%s]: failed to send status: %r", payload["replica_id"], e)
        return False


def send_status(
    collector_address: str,
    *,
    payload: dict,
) -> None:
    max_attempts = 5
    base_delay = 0.1

    for attempt in range(max_attempts):
        if _send_status_once(collector_address, payload):
            return

        # exponential backoff + jitter
        sleep_for = base_delay * (2**attempt) + random.uniform(0, 0.1)
        time.sleep(sleep_for)


def classify_fail_reason_from_log(log_tail: str) -> tuple[str, bool]:
    """Classify a failure using known patterns in the log tail.

    Returns:
        The failure reason and whether the failure is retryable.
    """
    base = "unhealthy_timeout"
    retryable = True

    if "Cannot provide a placement group" in log_tail:
        return "ray_pg_insufficient_capacity", False

    return base, retryable


def build_fail_reason(
    *,
    exit_code: int | None,
    exit_signal: int | None,
    log_path: str | None = None,
    restart_attempt: int | None = None,
    max_restarts: int | None = None,
) -> tuple[str, bool]:
    """
    Build a human-readable failure reason plus a `retryable` flag.

    The string is what we persist in SQLite; the boolean is for watchdog
    policy (e.g. avoid restarting in clearly non-recoverable cases like
    Ray placement-group capacity issues).
    """
    parts: list[str] = []
    retryable = True
    tail_text: str | None = None

    if exit_code is not None:
        parts.append(f"exit_code={exit_code}")
        if exit_code == 137:
            parts.append("(likely OOM / SIGKILL)")
    if exit_signal is not None:
        try:
            sig_name = signal.Signals(exit_signal).name
            parts.append(f"signal={sig_name}")
        except ValueError:
            parts.append(f"signal={exit_signal}")

    if restart_attempt is not None and max_restarts is not None:
        parts.append(f"restart_attempt={restart_attempt}/{max_restarts}")

    if log_path and os.path.exists(log_path):
        try:
            with open(log_path, "rb") as f:
                tail_bytes = f.read()[-4096:]
            tail_text = tail_bytes.decode(errors="replace")
            lines = tail_text.splitlines()[-10:]
            parts.append("log_tail:\n" + "\n".join(lines))
        except Exception:
            # Log collection is best-effort and must not obscure the original failure.
            parts.append(f"log_tail: <unavailable: error reading {log_path}>")

    if tail_text and "Cannot provide a placement group" in tail_text:
        parts.insert(0, "ray_pg_insufficient_capacity")
        retryable = False

    reason = " | ".join(parts).strip()
    if len(reason) > MAX_REASON_LEN:
        reason = reason[: MAX_REASON_LEN - 3] + "..."

    if not reason:
        reason = "unknown failure"

    return reason, retryable


def _check_http(url: str, timeout: float) -> bool:
    try:
        with request.urlopen(url, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except (urlerror.URLError, urlerror.HTTPError, TimeoutError, OSError, BadStatusLine) as exc:
        logger.debug("HTTP probe to %s failed: %r", url, exc)
        return False


def _run_cmd(
    argv: Sequence[str],
    timeout: float | None = None,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        list(argv),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _ray_cluster_ok(ray_prefix: Sequence[str]) -> bool:
    try:
        p = _run_cmd(
            [*ray_prefix, "ray", "status"],
            timeout=10.0,
        )
        return p.returncode == 0
    except Exception as e:
        logger.error("Ray status check failed: %r", e)
        return False


def _ray_capacity_ok(
    ray_prefix: Sequence[str],
    expected_tp: int | None,
    expected_workers: int | None,
) -> bool:
    if (expected_tp is None or expected_tp <= 0) and (
        expected_workers is None or expected_workers <= 0
    ):
        return True

    try:
        p = _run_cmd(
            [*ray_prefix, "ray", "list", "nodes", "--format=json"],
            timeout=10.0,
        )
        if p.returncode != 0:
            return False
        data = json.loads(p.stdout or "[]")
        total_gpu = 0.0
        available_workers = 0
        for n in data:
            if n.get("state") != "ALIVE":
                continue
            resources = n.get("resources_total", {}) or {}
            total_gpu += float(resources.get("GPU", 0))
            available_workers += 1

        if available_workers == 0:
            logger.warning("Ray has 0 ALIVE nodes")
            return False

        if (
            expected_workers is not None
            and expected_workers > 0
            and available_workers < expected_workers
        ):
            logger.warning(
                "Ray has %s ALIVE workers, expected at least %s",
                available_workers,
                expected_workers,
            )
            return False

        # Check total GPU capacity:
        # - If expected_workers is set: we expect TP GPUs per worker → TP * workers.
        # - If not: we just require at least TP GPUs somewhere in the cluster.
        if expected_tp is not None and expected_tp > 0:
            required_workers = expected_workers or 1
            required_total_gpus = float(expected_tp) * float(required_workers)

            if total_gpu < required_total_gpus:
                logger.warning(
                    "Ray has total_gpu=%s, expected at least %s (tp=%s, workers=%s)",
                    total_gpu,
                    required_total_gpus,
                    expected_tp,
                    required_workers,
                )
                return False
        return True
    except Exception as e:
        logger.error("Ray GPU capacity check failed: %r", e)
        return False


def _ray_probe_once(ray_cfg: WatchdogRayConfig, ray_prefix: Sequence[str]) -> bool:
    if not ray_cfg.enabled:
        return True
    alive = _ray_cluster_ok(ray_prefix)
    capacity = _ray_capacity_ok(ray_prefix, ray_cfg.expected_tp, ray_cfg.expected_workers)
    logger.debug("Ray cluster alive=%s, capacity_ok=%s", alive, capacity)
    return alive and capacity


@dataclass
class ReplicaMeta:
    swarm_id: str
    replica_id: int
    node: str
    port: int


def _mark_state(
    collector_address: str,
    meta: ReplicaMeta,
    cfg: WatchdogConfig,
    *,
    state: ReplicaState,
    http_ready: bool,
    pid: int | None,
    exit_code: int | None,
    exit_signal: int | None,
    fail_reason: str | None,
) -> None:
    payload = {
        "swarm_id": meta.swarm_id,
        "replica_id": meta.replica_id,
        "node": meta.node,
        "port": meta.port,
        "pid": pid,
        "state": state.value,
        "http_ready": http_ready,
        "exit_code": exit_code,
        "exit_signal": exit_signal,
        "fail_reason": fail_reason,
        "agent_version": cfg.agent_version,
    }

    send_status(
        collector_address,
        payload=payload,
    )


def _spawn_child_and_mark_running(
    collector_address: str,
    meta: ReplicaMeta,
    cfg: WatchdogConfig,
    child_argv: Sequence[str],
) -> tuple[subprocess.Popen, int]:
    # Mark STARTING
    _mark_state(
        collector_address,
        meta,
        cfg,
        state=ReplicaState.STARTING,
        http_ready=False,
        pid=None,
        exit_code=None,
        exit_signal=None,
        fail_reason=None,
    )

    # Spawn child in a session of its own, so that its process group holds every process it
    # starts and _stop_process_group can stop them together.
    child = subprocess.Popen(
        list(child_argv),
        stdin=subprocess.DEVNULL,
        text=True,
        start_new_session=True,
    )
    pid = child.pid or 0

    # Mark RUNNING
    _mark_state(
        collector_address,
        meta,
        cfg,
        state=ReplicaState.RUNNING,
        http_ready=False,
        pid=pid,
        exit_code=None,
        exit_signal=None,
        fail_reason=None,
    )
    return child, pid


def _signal_process_group(pgid: int, sig: int) -> bool:
    """Send ``sig`` to a process group; return False when the group no longer exists."""
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _stop_process_group(child: subprocess.Popen, grace_seconds: float) -> None:
    """Stop the child and every process it started, and reap the child.

    The child leads its own process group (see ``_spawn_child_and_mark_running``). Its
    descendants, such as an inference engine's worker processes, outlive it when only the
    child is signalled, or when it dies on its own, and keep holding resources such as GPU
    memory that a restarted child needs. Sends SIGTERM to the group, waits up to
    ``grace_seconds`` for it to empty, then sends SIGKILL.
    """
    pgid = child.pid
    _signal_process_group(pgid, signal.SIGTERM)
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        # Reap the child first: as a zombie it would still count as a member of the group.
        if child.poll() is not None and not _signal_process_group(pgid, 0):
            return
        time.sleep(0.1)
    _signal_process_group(pgid, signal.SIGKILL)
    child.wait()


def _restart_backoff_delay(cfg: WatchdogConfig, attempt: int) -> float:
    """Return the seconds to wait before restart attempt ``attempt``.

    Grows exponentially from ``restart_backoff_initial`` and is capped at
    ``restart_backoff_max`` so a replica that keeps dying does not hammer the
    scheduler at a fixed rate.

    Args:
        cfg: Watchdog configuration carrying the initial delay and the ceiling.
        attempt: 1-based restart attempt number.

    Returns:
        Delay in seconds, never above ``cfg.restart_backoff_max``.
    """
    delay = cfg.restart_backoff_initial * (2 ** max(0, attempt - 1))
    return min(delay, cfg.restart_backoff_max)


def _should_restart(exit_code: int, cfg: WatchdogConfig, restart_count: int) -> bool:
    if exit_code == RAY_FATAL_EXIT_CODE:
        return False
    if cfg.restart_policy == "never":
        return False
    if cfg.restart_policy == "on-failure" and exit_code == 0:
        return False
    return not (cfg.max_restarts is not None and restart_count >= cfg.max_restarts)


def _probe_and_update(
    collector_address: str,
    meta: ReplicaMeta,
    cfg: WatchdogConfig,
    pid: int,
    http_failures: int,
    http_ok_since: float | None,
    ray_ok_since: float | None,
    last_ray_probe: float,
    ray_prefix: Sequence[str],
    in_startup_grace: bool = False,
) -> tuple[int, float | None, float | None, float, ReplicaState, bool]:
    now = time.time()
    url = cfg.http_url()

    # HTTP probe
    http_ok = _check_http(url, cfg.http_timeout)
    if http_ok:
        http_failures = 0
        http_ok_since = http_ok_since or now
    else:
        http_failures += 1
        http_ok_since = None

    # Ray probe
    ray_ready = True
    if cfg.ray.enabled:
        should_probe = (last_ray_probe == 0.0) or (now - last_ray_probe >= cfg.ray.probe_interval_s)
        if should_probe:
            ray_single_ok = _ray_probe_once(cfg.ray, ray_prefix)
            last_ray_probe = now

            if ray_single_ok:
                # Only set the "ok since" timestamp on the *first* success
                if ray_ok_since is None:
                    ray_ok_since = now
            else:
                # Any failed probe resets the ok-since timer
                ray_ok_since = None

        ray_ready = ray_ok_since is not None and (now - ray_ok_since) >= cfg.ray.status_grace_s

    logger.debug("watchdog[%s] HTTP ok=%s, Ray Ready=%s", meta.replica_id, http_ok, ray_ready)
    ready_flag = bool(http_ok_since) and ray_ready

    # Running vs Unhealthy
    if in_startup_grace:
        # During startup, never mark UNHEALTHY just because HTTP is not ready yet
        state = ReplicaState.STARTING if not ready_flag else ReplicaState.RUNNING
        http_failures = 0
    else:
        state = (
            ReplicaState.UNHEALTHY
            if http_failures >= cfg.unhealthy_http_failures or not ray_ready
            else ReplicaState.RUNNING
        )

    logger.debug(
        "watchdog[%s] HTTP ready=%s, State=%s, HTTP Failures=%s, Ray ready=%s, Startup grace=%s",
        meta.replica_id,
        ready_flag,
        state,
        http_failures,
        ray_ready,
        in_startup_grace,
    )

    _mark_state(
        collector_address,
        meta,
        cfg,
        state=state,
        http_ready=ready_flag,
        pid=pid,
        exit_code=None,
        exit_signal=None,
        fail_reason=None,
    )

    return http_failures, http_ok_since, ray_ok_since, last_ray_probe, state, ray_ready


def _monitor_child_loop(
    collector_address: str,
    meta: ReplicaMeta,
    cfg: WatchdogConfig,
    child: subprocess.Popen,
    pid: int,
    stop_flag: dict,
    ray_prefix: Sequence[str],
    restart_count: int,
    log_dir: Path,
) -> tuple[int, bool, str | None]:
    """Monitor a single child process until it exits or we get a stop signal.

    Returns (exit_code, should_restart).
    """
    http_failures = 0
    http_ok_since: float | None = None
    ray_ok_since: float | None = None
    last_ray_probe = 0.0
    fail_reason: str | None = None
    unhealthy_since: float | None = None
    started_at = time.time()
    ever_ready = False

    while True:
        if stop_flag.get("stop"):
            # Graceful shutdown of the child and its descendants.
            _stop_process_group(child, cfg.kill_grace_seconds)
            _mark_state(
                collector_address,
                meta,
                cfg,
                state=ReplicaState.EXITED,
                http_ready=False,
                pid=pid,
                exit_code=child.returncode,
                exit_signal=None,
                fail_reason=None,
            )
            return 0, False, None

        ret = child.poll()
        if ret is not None:
            # Child exited. Stop the processes it left behind, which would otherwise keep
            # holding what a restarted child needs.
            _stop_process_group(child, cfg.kill_grace_seconds)
            # If it had *ever* been ready, a clean exit is still a failure from
            # the watchdog's perspective: we want to restart it.
            if ret == 0 and ever_ready:
                ret = 1
                fail_reason = (
                    "child exited cleanly after being RUNNING; "
                    "treating as failure to trigger restart"
                )

            state = ReplicaState.EXITED if ret == 0 else ReplicaState.FAILED

            retryable = True

            if state == ReplicaState.FAILED:
                log_path = log_dir / "vllm.log"
                fail_reason, retryable = build_fail_reason(
                    exit_code=ret,
                    log_path=log_path.as_posix() if log_path.exists() else None,
                    exit_signal=None,
                    restart_attempt=restart_count + 1,
                    max_restarts=cfg.max_restarts,
                )

            _mark_state(
                collector_address,
                meta,
                cfg,
                state=state,
                http_ready=False,
                pid=pid,
                exit_code=ret,
                exit_signal=None,
                fail_reason=fail_reason,
            )

            # Only restart if the failure is considered retryable
            should_restart = _should_restart(ret, cfg, restart_count) if retryable else False
            return ret, should_restart, fail_reason

        # Still running → probe and update status
        now = time.time()
        in_startup_grace = (now - started_at) < cfg.readiness_timeout

        (http_failures, http_ok_since, ray_ok_since, last_ray_probe, state, ray_ready) = (
            _probe_and_update(
                collector_address,
                meta,
                cfg,
                pid,
                http_failures,
                http_ok_since,
                ray_ok_since,
                last_ray_probe,
                ray_prefix,
                in_startup_grace=in_startup_grace,
            )
        )

        monitor_status = {
            "state": state,
            "http_failures": http_failures,
            "ray_ok_since": ray_ok_since,
            "last_ray_probe": last_ray_probe,
        }

        logger.debug(
            "watchdog[%s] Status: %s",
            meta.replica_id,
            json.dumps(monitor_status, separators=(",", ":")),
        )

        if state == ReplicaState.RUNNING:
            ever_ready = True

        if state != ReplicaState.UNHEALTHY:
            unhealthy_since = None
        else:
            if not in_startup_grace:
                unhealthy_since = unhealthy_since or time.time()
                if (
                    cfg.unhealthy_restart_after
                    and time.time() - unhealthy_since >= cfg.unhealthy_restart_after
                ):
                    # After sustained UNHEALTHY, restart the child and mark FAILED.
                    fail_reason = f"unhealthy_timeout>={cfg.unhealthy_restart_after}s"
                    _stop_process_group(child, cfg.kill_grace_seconds)

                    raw_ret = child.returncode
                    ret = raw_ret if raw_ret not in (None, 0) else 1

                    logger.warning(
                        "watchdog[%s] Marking FAILED due to sustained UNHEALTHY state",
                        meta.replica_id,
                    )

                    if not ray_ready:
                        fail_reason += (
                            "|ray_capacity_exhausted: alive nodes/GPUs < expected; "
                            "letting Slurm requeue the job"
                        )
                        ret = RAY_FATAL_EXIT_CODE

                    _mark_state(
                        collector_address,
                        meta,
                        cfg,
                        state=ReplicaState.FAILED,
                        http_ready=False,
                        pid=pid,
                        exit_code=ret,
                        exit_signal=None,
                        fail_reason=fail_reason,
                    )
                    should_restart = _should_restart(ret, cfg, restart_count)

                    logger.debug(
                        "watchdog[%s] should_restart = %s", meta.replica_id, should_restart
                    )
                    return ret, should_restart, fail_reason

        time.sleep(cfg.probe_interval)


def run_watchdog(
    collector_address: str,
    swarm_id: str,
    replica_id: int,
    node: str,
    port: int,
    cfg: WatchdogConfig,
    child_argv: Sequence[str],
    log_dir: Path,
    ray_exec_prefix: Sequence[str] | None = None,
) -> int:
    """
    Orchestrate spawn/monitor/restart for a single replica.

    - Spawns child
    - Monitors it until exit or stop signal
    - Decides whether to restart based on restart_policy/max_restarts
    """
    if not child_argv:
        logger.error("no child command provided")
        return 1

    cfg.port = port

    ray_prefix: Sequence[str] = ray_exec_prefix or []

    meta = ReplicaMeta(
        swarm_id=swarm_id,
        replica_id=replica_id,
        node=node,
        port=port,
    )

    stop_flag = {"stop": False}

    def _handle_sigterm(signum, frame):
        stop_flag["stop"] = True

    signal.signal(signal.SIGTERM, _handle_sigterm)
    signal.signal(signal.SIGINT, _handle_sigterm)

    restart_count = 0

    while True:
        child, pid = _spawn_child_and_mark_running(collector_address, meta, cfg, child_argv)

        logger.info("watchdog[%s]: spawned child with pid %s", meta.replica_id, pid)
        exit_code, should_restart, fail_reason = _monitor_child_loop(
            collector_address,
            meta,
            cfg,
            child,
            pid,
            stop_flag,
            ray_prefix,
            restart_count,
            log_dir,
        )

        exit_status = {
            "exit_code": exit_code,
            "should_restart": should_restart,
            "fail_reason": fail_reason,
        }

        _emit_exit_summary(meta.replica_id, exit_status)

        if not should_restart:
            return exit_code

        restart_count += 1

        logger.info("watchdog[%s]: restarting child (attempt #%s)", meta.replica_id, restart_count)

        _mark_state(
            collector_address,
            meta,
            cfg,
            state=ReplicaState.RESTARTING,
            http_ready=False,
            pid=None,
            exit_code=exit_code,
            exit_signal=None,
            fail_reason=fail_reason,
        )
        time.sleep(_restart_backoff_delay(cfg, restart_count))


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Domyn-Swarm watchdog (spawn & monitor a single vLLM replica)."
    )
    parser.add_argument("--swarm-id", required=True, help="Swarm identifier.")
    parser.add_argument("--replica-id", type=int, required=True, help="Replica index.")
    parser.add_argument("--node", required=True, help="Node hostname for diagnostics.")
    parser.add_argument("--port", type=int, required=True, help="HTTP port for vLLM.")
    parser.add_argument(
        "--log-dir",
        type=str,
        required=True,
        help="Directory where vLLM logs are stored.",
    )
    parser.add_argument(
        "--agent-version",
        default=os.environ.get("DSWARM_AGENT_VERSION", "unknown"),
        help="Watchdog/agent version string.",
    )

    parser.add_argument(
        "--http-path",
        type=str,
        default="/health",
        help="HTTP health check path (default: /health).",
    )
    parser.add_argument(
        "--probe-interval",
        type=float,
        default=30.0,
        help="Probe interval in seconds (default: 30).",
    )
    parser.add_argument(
        "--http-timeout",
        type=float,
        default=2.0,
        help="HTTP timeout in seconds (default: 2).",
    )
    parser.add_argument(
        "--readiness-timeout",
        type=float,
        default=600.0,
        help="Seconds to wait for initial readiness (default: 600).",
    )
    parser.add_argument(
        "--restart-policy",
        choices=["always", "on-failure", "never"],
        default="on-failure",
        help="Restart policy for child process (default: on-failure).",
    )
    parser.add_argument(
        "--restart-backoff",
        type=float,
        default=5.0,
        help="Seconds to sleep before restarting the child (default: 5).",
    )
    parser.add_argument(
        "--restart-backoff-max",
        type=float,
        default=60.0,
        help="Upper bound in seconds for the exponential restart backoff (default: 60).",
    )
    parser.add_argument(
        "--kill-grace-seconds",
        type=float,
        default=10.0,
        help="Seconds to wait after SIGTERM before sending SIGKILL (default: 10).",
    )
    parser.add_argument(
        "--log-level",
        choices=["debug", "info", "warning", "error"],
        default="info",
        help="Verbosity of the watchdog's own diagnostics (default: info).",
    )
    parser.add_argument(
        "--max-restarts",
        type=int,
        default=3,
        help="Maximum number of restarts (default: 3).",
    )
    parser.add_argument(
        "--unhealthy-http-failures",
        type=int,
        default=3,
        help="Consecutive HTTP failures before marking replica UNHEALTHY.",
    )
    parser.add_argument(
        "--unhealthy-restart-after",
        type=float,
        default=120.0,
        help="Seconds in UNHEALTHY state before considering restart.",
    )

    parser.add_argument(
        "--ray-enabled",
        type=int,
        default=0,
        help="Enable Ray-aware checks (0/1). Default: 0 (disabled).",
    )
    parser.add_argument(
        "--ray-expected-tp",
        type=int,
        default=0,
        help="Expected tensor-parallel (GPU) capacity. 0 => ignore capacity.",
    )
    parser.add_argument(
        "--ray-expected-workers",
        type=int,
        default=0,
        help="Expected number of Ray workers/nodes. 0 => ignore worker count.",
    )
    parser.add_argument(
        "--ray-timeout",
        type=float,
        default=120.0,
        help="Max seconds to wait for Ray to become healthy (used via grace window).",
    )
    parser.add_argument(
        "--ray-grace",
        type=float,
        default=10.0,
        help="Seconds Ray must stay healthy before considered ready (grace window).",
    )
    parser.add_argument(
        "--ray-probe-interval",
        type=float,
        default=30.0,
        help="How often to probe Ray once child is running.",
    )
    parser.add_argument(
        "--ray-exec-prefix",
        nargs="*",
        default=None,
        help=(
            "Command prefix for Ray CLI (e.g. 'singularity exec instance://ray_head'). "
            "If omitted, Ray CLI is run directly (inside container)."
        ),
    )
    parser.add_argument(
        "--collector-address",
        type=str,
        default="localhost:9100",
        help="Address and port of the Domyn-Swarm metrics collector.",
    )
    parser.add_argument(
        "child",
        nargs=argparse.REMAINDER,
        help="Child command to run (must appear after '--').",
    )

    return parser.parse_args(argv)


def split_watchdog_and_child(argv: list[str]) -> tuple[list[str], list[str]]:
    """
    Split full argv into:
      - watchdog_argv: flags for this script
      - child_argv: everything after the standalone `--`
    Example:
      watchdog.py --foo 1 --bar x -- child cmd
      -> watchdog_argv = ['--foo', '1', '--bar', 'x']
         child_argv    = ['child', 'cmd']
    """
    if "--" in argv:
        sep = argv.index("--")
        watchdog_argv = argv[:sep]
        child_argv = argv[sep + 1 :]
    else:
        watchdog_argv = argv
        child_argv = []
    return watchdog_argv, child_argv


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]

    watchdog_argv, child_argv = split_watchdog_and_child(argv)

    args = _parse_args(watchdog_argv)
    _configure_logging(args.log_level)

    logger.debug("Watchdog args: %s", " ".join(watchdog_argv))
    logger.debug("vLLM args: %s", " ".join(child_argv))

    if not child_argv:
        logger.error("no child command provided after '--'")
        return 1

    logger.debug("restart_policy=%s, max_restarts=%s", args.restart_policy, args.max_restarts)

    cfg = WatchdogConfig(
        host="127.0.0.1",  # typically localhost inside the replica node
        port=args.port,
        http_path=_ensure_leading_slash(args.http_path),
        http_timeout=args.http_timeout,
        probe_interval=args.probe_interval,
        unhealthy_http_failures=args.unhealthy_http_failures,
        unhealthy_restart_after=args.unhealthy_restart_after,
        restart_policy=args.restart_policy,
        restart_backoff_initial=args.restart_backoff,
        restart_backoff_max=args.restart_backoff_max,
        kill_grace_seconds=args.kill_grace_seconds,
        max_restarts=args.max_restarts,
        agent_version=args.agent_version,
        log_level=args.log_level,
        readiness_timeout=args.readiness_timeout,
        ray=WatchdogRayConfig(
            enabled=bool(args.ray_enabled),
            expected_tp=args.ray_expected_tp or None,
            expected_workers=args.ray_expected_workers or None,
            probe_timeout_s=args.ray_timeout,
            status_grace_s=args.ray_grace,
            probe_interval_s=args.ray_probe_interval,
        ),
    )

    ray_prefix: Sequence[str] | None = args.ray_exec_prefix or None

    return run_watchdog(
        collector_address=args.collector_address,
        swarm_id=args.swarm_id,
        replica_id=args.replica_id,
        node=args.node,
        port=args.port,
        cfg=cfg,
        child_argv=child_argv,
        ray_exec_prefix=ray_prefix,
        log_dir=Path(args.log_dir),
    )


if __name__ == "__main__":
    raise SystemExit(main())
