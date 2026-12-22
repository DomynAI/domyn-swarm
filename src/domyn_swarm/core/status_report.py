# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""Collect swarm status and build the stable `status -o json` payload."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from domyn_swarm.config.slurm import SlurmConfig
    from domyn_swarm.core.swarm import DomynLLMSwarm
    from domyn_swarm.platform.protocols import ServingStatus
    from domyn_swarm.runtime.status import ReplicaStatusRow, SwarmReplicaSummary

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StatusInputs:
    """Raw observations a status payload is built from."""

    serving_status: ServingStatus | None
    replica_summary: SwarmReplicaSummary | None
    replica_rows: list[ReplicaStatusRow]
    errors: list[str]
    scheduler_end_time: datetime | None = None


def collect_status_inputs(swarm: DomynLLMSwarm, name: str) -> StatusInputs:
    """Query serving status and watchdog replica data, recording failures in `errors`."""
    from domyn_swarm.runtime.status import read_replica_statuses, read_swarm_summary

    errors: list[str] = []
    serving_status = None
    try:
        serving_status = swarm.status()
    except Exception as e:
        logger.debug(f"Could not query serving status: {e}")
        errors.append(f"serving_status: {e}")

    replica_summary = None
    replica_rows = []

    try:
        replica_summary = read_swarm_summary(swarm.watchdog_db_path, swarm_id=name)
    except Exception as e:
        logger.debug(f"Could not read swarm replica summary: {e}")
        errors.append(f"replica_summary: {e}")

    try:
        replica_rows = read_replica_statuses(swarm.watchdog_db_path, swarm_id=name)
    except Exception as e:
        logger.debug(f"Could not read swarm replica rows: {e}")
        errors.append(f"replica_rows: {e}")

    scheduler_end_time = None
    if swarm.platform == "slurm":
        try:
            scheduler_end_time = _slurm_end_time(swarm)
        except Exception as e:
            logger.debug(f"Could not read scheduler end time: {e}")
            errors.append(f"scheduler_end_time: {e}")

    return StatusInputs(serving_status, replica_summary, replica_rows, errors, scheduler_end_time)


def _slurm_end_time(swarm: DomynLLMSwarm) -> datetime | None:
    """Return the earlier end time of the swarm and load-balancer jobs.

    Returns `None` when there are no jobs or any job's end time is unknown.
    """
    from domyn_swarm.backends.slurm.driver import SlurmDriver

    meta = swarm.serving_handle.meta if swarm.serving_handle is not None else {}
    jobids = [j for j in (meta.get("jobid"), meta.get("lb_jobid")) if j is not None]
    if not jobids:
        return None
    driver = SlurmDriver(swarm.cfg)
    end_times = [driver.get_job_end_time(int(j)) for j in jobids]
    if any(t is None for t in end_times):
        return None
    return min(t for t in end_times if t is not None)


def router_type(swarm) -> str | None:
    """Return the Slurm load-balancer router type, or `None` for other backends."""
    from domyn_swarm.config.slurm import SlurmConfig

    backend = swarm.cfg.backend
    return backend.endpoint.router.type if isinstance(backend, SlurmConfig) else None


def parse_slurm_time_limit(value: str) -> timedelta | None:
    """Parse a Slurm ``time_limit`` string into a ``timedelta``.

    Accepts the formats documented in ``sbatch(1)``:
    ``minutes``, ``minutes:seconds``, ``hours:minutes:seconds``,
    ``days-hours``, ``days-hours:minutes``, ``days-hours:minutes:seconds``.
    Returns ``None`` if the input cannot be parsed.
    """
    if not value or not isinstance(value, str):
        return None
    s = value.strip()
    if not s:
        return None

    days = 0
    if "-" in s:
        d_str, _, rest = s.partition("-")
        try:
            days = int(d_str)
        except ValueError:
            return None
        s = rest

    parts = s.split(":") if s else []
    try:
        nums = [int(p) for p in parts] if parts else []
    except ValueError:
        return None

    hours = minutes = seconds = 0
    if "-" in value:
        # days-hours[:minutes[:seconds]]
        if len(nums) == 1:
            hours = nums[0]
        elif len(nums) == 2:
            hours, minutes = nums
        elif len(nums) == 3:
            hours, minutes, seconds = nums
        else:
            return None
    else:
        # minutes | minutes:seconds | hours:minutes:seconds
        if len(nums) == 1:
            minutes = nums[0]
        elif len(nums) == 2:
            minutes, seconds = nums
        elif len(nums) == 3:
            hours, minutes, seconds = nums
        else:
            return None

    return timedelta(days=days, hours=hours, minutes=minutes, seconds=seconds)


def slurm_lifetime(backend: SlurmConfig) -> timedelta | None:
    """Return the longest time a Slurm deployment of `backend` can serve.

    The endpoint ends with the earlier of the replica job (`time_limit`) and
    the load-balancer job (`endpoint.wall_time`). A colocated load balancer runs
    inside the replica job, so only `time_limit` applies. Limits that do not
    parse are ignored, and `None` means neither parses.
    """
    limits = [parse_slurm_time_limit(backend.time_limit)]
    if not backend.endpoint.colocate:
        limits.append(parse_slurm_time_limit(backend.endpoint.wall_time))
    parsed = [limit for limit in limits if limit is not None]
    return min(parsed) if parsed else None


def build_status_payload(name: str, swarm: DomynLLMSwarm, inputs: StatusInputs) -> dict:
    """Build the stable JSON payload for `domyn-swarm status -o json`.

    The schema is a public contract; change it with care.
    """
    from datetime import UTC

    from domyn_swarm.core.fingerprint import config_fingerprint
    from domyn_swarm.core.state.state_manager import SwarmStateManager
    from domyn_swarm.platform.protocols import ServingPhase

    serving_status = inputs.serving_status
    replica_summary = inputs.replica_summary
    replica_rows = inputs.replica_rows
    errors = inputs.errors

    phase = serving_status.phase.value if serving_status is not None else ServingPhase.UNKNOWN.value
    endpoint = (
        serving_status.url if serving_status is not None and serving_status.url else swarm.endpoint
    )

    summary_dict = None
    if replica_summary is not None:
        summary_dict = {
            "total": replica_summary.total,
            "running": replica_summary.running,
            "http_ready": replica_summary.http_ready,
            "failed": replica_summary.failed,
            "fail_reasons": replica_summary.fail_reasons,
            "example_fail_reason": replica_summary.example_fail_reason,
        }

    replicas_list = [
        {
            "replica_id": r.replica_id,
            "node": r.node,
            "port": r.port,
            "state": r.state,
            "http_ready": bool(r.http_ready) if r.http_ready is not None else None,
            "exit_code": r.exit_code,
            "exit_signal": r.exit_signal,
            "fail_reason": r.fail_reason,
            "last_seen": r.last_seen,
            "url": (f"http://{r.node}:{r.port}" if r.node and r.port is not None else None),
        }
        for r in replica_rows
    ]

    if replica_summary is not None and replica_summary.total > 0:
        ready = (
            phase == ServingPhase.RUNNING.value
            and replica_summary.http_ready == replica_summary.total
            and replica_summary.failed == 0
        )
    else:
        ready = phase == ServingPhase.RUNNING.value

    started_at_iso: str | None = None
    expires_at_iso: str | None = None
    try:
        creation_dt = SwarmStateManager.get_creation_dt(name)
    except Exception as e:
        logger.debug(f"Could not read creation_dt: {e}")
        creation_dt = None
        errors.append(f"creation_dt: {e}")

    if creation_dt is not None:
        started_at = (
            creation_dt if creation_dt.tzinfo is not None else creation_dt.replace(tzinfo=UTC)
        )
        started_at_iso = started_at.isoformat()

        if inputs.scheduler_end_time is not None:
            expires_at_iso = inputs.scheduler_end_time.isoformat()
        elif swarm.cfg.backend is not None and swarm.cfg.backend.type == "slurm":
            lifetime = slurm_lifetime(swarm.cfg.backend)
            if lifetime is not None:
                expires_at_iso = (started_at + lifetime).isoformat()

    slurm_jobs: list[dict] | None = None
    if swarm.platform == "slurm" and swarm.serving_handle is not None:
        meta = swarm.serving_handle.meta or {}
        jobs: list[dict] = []
        if meta.get("jobid") is not None:
            jobs.append({"role": "swarm", "jobid": meta.get("jobid")})
        if meta.get("lb_jobid") is not None:
            jobs.append(
                {
                    "role": "load_balancer",
                    "jobid": meta.get("lb_jobid"),
                    "node": meta.get("lb_node"),
                    "router": router_type(swarm),
                }
            )
        slurm_jobs = jobs

    payload: dict = {
        "schema_version": 1,
        "name": name,
        "base_name": swarm.cfg.name,
        "fingerprint": config_fingerprint(swarm.cfg),
        "backend": swarm.platform,
        "phase": phase,
        "state": phase,
        "ready": ready,
        "endpoint": endpoint,
        "started_at": started_at_iso,
        "expires_at": expires_at_iso,
        "replicas": {
            "summary": summary_dict,
            "items": replicas_list,
        },
        "slurm_jobs": slurm_jobs,
        "detail": (serving_status.detail if serving_status is not None else None),
        "errors": errors or None,
    }
    return payload
