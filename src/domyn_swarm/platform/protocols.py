# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import sys
from typing import Any, Protocol, runtime_checkable


class JobStatus(str, Enum):
    """Standardized job lifecycle states across platforms."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


def coerce_job_status(status: object, *, default: JobStatus = JobStatus.PENDING) -> JobStatus:
    """Normalize arbitrary status payloads to ``JobStatus``.

    Args:
        status: Raw status value (enum/string/object with ``value``).
        default: Fallback status when normalization fails.

    Returns:
        Normalized ``JobStatus`` value.
    """
    if isinstance(status, JobStatus):
        return status
    raw_status = getattr(status, "value", status)
    status_str = str(raw_status).strip().upper()
    try:
        return JobStatus(status_str)
    except ValueError:
        return default


class ServingPhase(str, Enum):
    """Standardized serving endpoint lifecycle phases across platforms."""

    UNKNOWN = "UNKNOWN"
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    FAILED = "FAILED"
    STOPPED = "STOPPED"
    INITIALIZING = "INITIALIZING"


@dataclass
class ServingStatus:
    phase: ServingPhase
    url: str | None
    detail: dict[str, Any] | None = None


@dataclass
class ServingHandle:
    """Opaque handle for a serving endpoint on any platform.

    Attributes
    ----------
    id: str
        Provider-specific identifier (e.g., Azure endpoint name, Lepton endpoint ID,
        Slurm LB jobid, etc.).
    url: str
        Base URL to call (e.g., "https://.../v1"). Empty until ready.
    meta: dict[str, Any]
        Arbitrary metadata (ports, job ids, workspace, resource shape, etc.).
    """

    id: str
    url: str
    meta: dict[str, Any]


@dataclass
class JobHandle:
    """Opaque handle for a compute job that targets a serving endpoint.

    Attributes
    ----------
    id: str
        Provider-specific job identifier (e.g., Azure job name, Lepton Job ID,
        local PID for detached Slurm srun, etc.).
    status: JobStatus
        Current status, best-effort normalized.
    meta: dict[str, Any]
        Arbitrary metadata to assist monitoring/canceling.
    """

    id: str
    status: JobStatus
    meta: dict[str, Any]

    @property
    def pid(self) -> int | None:
        """Detached process ID from ``meta["pid"]``, or ``None`` if unset or not an integer."""
        pid = self.meta.get("pid")
        if isinstance(pid, int):
            return pid
        if isinstance(pid, str):
            try:
                return int(pid)
            except ValueError:
                return None
        return None

    @property
    def external_id(self) -> str | None:
        """Provider-specific identifier from ``meta["external_id"]``, if present."""
        external_id = self.meta.get("external_id")
        return None if external_id is None else str(external_id)


@dataclass
class JobProbe:
    """Best-effort non-blocking job status probe result.

    Attributes
    ----------
    status : JobStatus
        Normalized job status reported by the backend.
    raw_status : str | None
        Optional provider-specific raw state string.
    source : str
        Source that produced this probe (for example, ``slurm`` or ``lepton``).
    error : str | None
        Optional error string when probing failed.
    """

    status: JobStatus
    raw_status: str | None = None
    source: str = "backend"
    error: str | None = None


@runtime_checkable
class ServingBackend(Protocol):
    """Create/update/delete a serving endpoint.

    This represents the "Create an endpoint" half of the user's target model.
    """

    def create_or_update(self, name: str, spec: dict, extras: dict) -> ServingHandle: ...

    def wait_ready(self, handle: ServingHandle, timeout_s: int, extras: dict) -> ServingHandle: ...

    def delete(self, handle: ServingHandle) -> None: ...

    def ensure_ready(self, handle: ServingHandle): ...

    def status(self, handle: ServingHandle) -> ServingStatus: ...


@runtime_checkable
class ComputeBackend(Protocol):
    """Run a container/command targeting a given endpoint.

    This represents the "Submit a job which targets said endpoint" half.
    """

    def submit(
        self,
        *,
        name: str,
        image: str | None,
        command: Sequence[str],
        env: Mapping[str, str] | None = None,
        resources: dict | None = None,
        detach: bool = False,
        nshards: int | None = None,
        shard_id: int | None = None,
        extras: dict | None = None,
    ) -> JobHandle: ...

    def wait(self, handle: JobHandle, *, stream_logs: bool = True) -> JobStatus: ...

    def cancel(self, handle: JobHandle) -> None: ...

    def probe(self, handle: JobHandle) -> JobProbe: ...

    def default_python(self, cfg) -> str: ...

    def default_image(self, cfg) -> str | None: ...

    def default_resources(self, cfg) -> dict | None: ...

    def default_env(self, cfg) -> dict[str, str]: ...


class DefaultComputeMixin:
    def default_python(self, cfg) -> str:
        return sys.executable

    def default_image(self, cfg) -> str | None:
        return None

    def default_resources(self, cfg) -> dict | None:
        return None

    def default_env(self, cfg) -> dict[str, str]:
        return {}

    def probe(self, handle: JobHandle) -> JobProbe:
        """Return current handle status when backend probing is unavailable.

        Args:
            handle: Job handle to probe.

        Returns:
            A best-effort probe payload based on current handle state.
        """
        return JobProbe(status=handle.status, source="local")
