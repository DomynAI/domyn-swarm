# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""Pick one live deployment of a base name from status payloads."""

from __future__ import annotations

from datetime import datetime, timedelta
import logging
from typing import TYPE_CHECKING

from domyn_swarm.exceptions import AmbiguousDeploymentError, NoQualifyingDeploymentError

if TYPE_CHECKING:
    from domyn_swarm.core.swarm import DomynLLMSwarm

logger = logging.getLogger(__name__)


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
