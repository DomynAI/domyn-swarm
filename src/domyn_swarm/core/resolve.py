# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""Pick, wait for or deploy the live deployment of a base name."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import logging
from typing import TYPE_CHECKING, Literal

from domyn_swarm.core.fingerprint import config_fingerprint, serving_diff
from domyn_swarm.core.state.lock import deployment_lock
from domyn_swarm.core.status_report import slurm_lifetime
from domyn_swarm.exceptions import (
    AmbiguousDeploymentError,
    ConfigMismatchError,
    MinTtlTooLongError,
    NoQualifyingDeploymentError,
)
from domyn_swarm.helpers.logger import setup_logger
from domyn_swarm.platform.protocols import ServingPhase

if TYPE_CHECKING:
    from domyn_swarm.config.swarm import DomynLLMSwarmConfig
    from domyn_swarm.core.swarm import DomynLLMSwarm

logger = setup_logger(__name__, level=logging.INFO)


def _parse(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def _null_latest(value: datetime | None) -> tuple[bool, float]:
    return (value is None, value.timestamp() if value else 0.0)


def _null_earliest(value: datetime | None) -> tuple[bool, float]:
    return (value is not None, value.timestamp() if value else 0.0)


def select_deployment(
    payloads: list[dict],
    *,
    base_name: str,
    now: datetime,
    min_ttl: timedelta | None = None,
    fingerprint: str | None = None,
) -> dict:
    """Choose the payload of the deployment to reuse.

    A payload qualifies when it is ready, matches `fingerprint` (if given) and
    expires no earlier than `now + min_ttl` (a null expiry always passes). The
    latest expiry wins, with null counting as the latest and the later start
    breaking ties.

    Args:
        payloads: Status payloads of the deployments of one base name.
        base_name: Base name, used only in error messages.
        now: Reference time for the `min_ttl` check.
        min_ttl: Minimum remaining lifetime required.
        fingerprint: Required serving fingerprint.

    Returns:
        The payload of the winning deployment.

    Raises:
        NoQualifyingDeploymentError: If no payload qualifies.
        AmbiguousDeploymentError: If qualifying payloads carry more than one
            fingerprint and `fingerprint` is not given.
    """
    required_until = now + (min_ttl or timedelta())
    reasons: dict[str, str] = {}
    qualifying: list[dict] = []
    for payload in payloads:
        name = payload["name"]
        expires_at = _parse(payload.get("expires_at"))
        if not payload.get("ready"):
            reasons[name] = f"not ready (phase {payload.get('phase')})"
        elif fingerprint is not None and payload.get("fingerprint") != fingerprint:
            reasons[name] = f"fingerprint {payload.get('fingerprint')} does not match"
        elif expires_at is not None and expires_at < required_until:
            reasons[name] = (
                f"expires {payload['expires_at']}, before the required {required_until.isoformat()}"
            )
        else:
            qualifying.append(payload)

    if not qualifying:
        raise NoQualifyingDeploymentError(base_name, reasons)

    by_fingerprint: dict[str, list[str]] = {}
    for payload in qualifying:
        by_fingerprint.setdefault(payload["fingerprint"], []).append(payload["name"])
    if len(by_fingerprint) > 1:
        raise AmbiguousDeploymentError(base_name, by_fingerprint)

    return max(
        qualifying,
        key=lambda p: (
            _null_latest(_parse(p.get("expires_at"))),
            _null_earliest(_parse(p.get("started_at"))),
        ),
    )


def live_payloads(base_name: str) -> list[tuple[DomynLLMSwarm, dict]]:
    """Load every recorded deployment of a base name with its status payload.

    Records that cannot be loaded are skipped. Status query failures are kept
    in the payload by `collect_status_inputs`.
    """
    from domyn_swarm.core.state.state_manager import SwarmStateManager
    from domyn_swarm.core.status_report import build_status_payload, collect_status_inputs
    from domyn_swarm.core.swarm import DomynLLMSwarm

    results: list[tuple[DomynLLMSwarm, dict]] = []
    for name in SwarmStateManager.list_by_base_name(base_name):
        try:
            swarm = DomynLLMSwarm.from_state(name)
        except Exception:
            logger.debug("Skipping unloadable record %s", name, exc_info=True)
            continue
        inputs = collect_status_inputs(swarm, name)
        results.append((swarm, build_status_payload(name, swarm, inputs)))
    return results


@dataclass(frozen=True)
class EnsureResult:
    """The deployment returned by `ensure_deployment`.

    Attributes:
        swarm: The ready swarm.
        reused: Whether the deployment existed before this call.
    """

    swarm: DomynLLMSwarm
    reused: bool


def ensure_deployment(
    cfg: DomynLLMSwarmConfig,
    *,
    min_ttl: timedelta | None = None,
    preflight: bool = True,
    lock_timeout_s: float = 300.0,
) -> EnsureResult:
    """Return a ready deployment of `cfg`, reusing a live one when it qualifies.

    See `DomynLLMSwarm.ensure`, which documents the behavior and errors.

    A live deployment whose `expires_at` has passed is treated as dead, because
    Slurm status falls back to pending or initializing for jobs it no longer
    knows. A Slurm job that stays queued longer than its own time limit
    therefore looks expired, so a new deployment can be submitted next to it.
    """
    _check_min_ttl(cfg, min_ttl)

    retried = False
    while True:
        with deployment_lock(cfg.name, timeout_s=lock_timeout_s):
            action, swarm = _reuse_wait_or_submit(cfg, min_ttl=min_ttl, preflight=preflight)
        if action == "submitted":
            swarm._await_ready()
            return EnsureResult(swarm=swarm, reused=False)
        if action == "wait":
            try:
                swarm._await_ready(cleanup_on_failure=False)
            except Exception:
                if retried:
                    raise
                retried = True
                logger.warning(
                    "Waiting for deployment %s failed; looking up again", swarm.name, exc_info=True
                )
                continue
        return EnsureResult(swarm=swarm, reused=True)


def _slurm_lifetime(cfg: DomynLLMSwarmConfig) -> timedelta | None:
    backend = cfg.backend
    if backend is None or backend.type != "slurm":
        return None
    return slurm_lifetime(backend)


def _check_min_ttl(cfg: DomynLLMSwarmConfig, min_ttl: timedelta | None) -> None:
    backend = cfg.backend
    if min_ttl is None or backend is None or backend.type != "slurm":
        return
    lifetime = slurm_lifetime(backend)
    if lifetime is None or min_ttl <= lifetime:
        return
    raise MinTtlTooLongError(
        min_ttl,
        lifetime,
        time_limit=backend.time_limit,
        wall_time=None if backend.endpoint.colocate else backend.endpoint.wall_time,
    )


def _reuse_wait_or_submit(
    cfg: DomynLLMSwarmConfig, *, min_ttl: timedelta | None, preflight: bool
) -> tuple[Literal["reuse", "wait", "submitted"], DomynLLMSwarm]:
    """Decide on the deployment to return; submit a new one if none fits.

    Must run under the deployment lock of `cfg.name`.

    Raises:
        ConfigMismatchError: If a live deployment has another fingerprint.
    """
    from domyn_swarm.core.swarm import DomynLLMSwarm

    now = datetime.now(UTC)
    fingerprint = config_fingerprint(cfg)
    live = [(s, p) for s, p in live_payloads(cfg.name) if _is_live(p, now)]
    for swarm, payload in live:
        if payload.get("fingerprint") != fingerprint:
            raise ConfigMismatchError(payload["name"], serving_diff(swarm.cfg, cfg))

    try:
        chosen = select_deployment(
            [payload for _, payload in live],
            base_name=cfg.name,
            now=now,
            min_ttl=min_ttl,
            fingerprint=fingerprint,
        )
    except NoQualifyingDeploymentError:
        pass
    else:
        return "reuse", next(s for s, p in live if p["name"] == chosen["name"])

    target = _wait_target(live, now=now, min_ttl=min_ttl)
    if target is not None:
        return "wait", target

    swarm = DomynLLMSwarm(cfg=cfg, preflight=preflight)
    swarm._submit()
    logger.info("Submitted deployment %s", swarm.name)
    return "submitted", swarm


def _is_live(payload: dict, now: datetime) -> bool:
    expires_at = _parse(payload.get("expires_at"))
    live_phase = _is_starting(payload) or payload.get("phase") == ServingPhase.RUNNING
    return live_phase and (expires_at is None or expires_at >= now)


def _is_starting(payload: dict) -> bool:
    return payload.get("phase") in (ServingPhase.PENDING, ServingPhase.INITIALIZING)


def _is_awaitable(payload: dict) -> bool:
    if _is_starting(payload):
        return True
    summary = (payload.get("replicas") or {}).get("summary")
    no_failures = summary is None or summary["failed"] == 0
    return payload.get("phase") == ServingPhase.RUNNING and no_failures


def _wait_target(
    live: list[tuple[DomynLLMSwarm, dict]], *, now: datetime, min_ttl: timedelta | None
) -> DomynLLMSwarm | None:
    """Pick the starting deployment that will live longest, if it lives long enough.

    Pending and initializing deployments are awaited. A running deployment that
    is not ready is awaited while it has no failed replicas, because its
    replicas are still loading. With a failed replica it is degraded, and
    `_await_ready` returns as soon as its load balancer answers, so waiting on
    it returns a degraded endpoint.

    A pending Slurm deployment expires no earlier than `now` plus its Slurm
    lifetime (see `slurm_lifetime`); otherwise the payload's `expires_at` is
    the bound. A null bound means no limit.
    """
    required_until = now + (min_ttl or timedelta())
    candidates: list[tuple[datetime | None, DomynLLMSwarm]] = []
    for swarm, payload in live:
        if not _is_awaitable(payload):
            continue
        lifetime = _slurm_lifetime(swarm.cfg)
        if payload.get("phase") == ServingPhase.PENDING and lifetime is not None:
            lower_bound: datetime | None = now + lifetime
        else:
            lower_bound = _parse(payload.get("expires_at"))
        if lower_bound is None or lower_bound >= required_until:
            candidates.append((lower_bound, swarm))
    if not candidates:
        return None
    return max(candidates, key=lambda c: _null_latest(c[0]))[1]
