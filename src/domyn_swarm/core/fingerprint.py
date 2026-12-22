# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""Fingerprint of what a swarm serves, and a readable diff between two configs.

The fingerprint is `v1:` followed by the first 16 hex characters of the SHA-256
of the canonical JSON (sorted keys, compact separators) of `serving_identity`.
It covers `backend_type`, `model`, `revision`, `image`, `args` and `env`, and
excludes capacity and lifecycle fields such as `name`, `replicas` and
`time_limit`. A missing `env` and an empty `env` are the same. Any change to
the covered fields or to the algorithm needs a new prefix (`v2:`).

The fingerprint is computed on demand and never stored.
"""

from __future__ import annotations

import copy
import hashlib
import json

from domyn_swarm.config.swarm import DomynLLMSwarmConfig


def serving_identity(cfg: DomynLLMSwarmConfig) -> dict[str, object]:
    """Return the configuration fields that define what an endpoint serves."""
    return {
        "backend_type": cfg.backend.type if cfg.backend is not None else None,
        "model": cfg.model,
        "revision": cfg.revision,
        "image": str(cfg.image),
        "args": cfg.args,
        "env": _env(cfg),
    }


def _env(cfg: DomynLLMSwarmConfig) -> dict[str, str]:
    return dict(cfg.env or {})


def config_fingerprint(cfg: DomynLLMSwarmConfig) -> str:
    """Return the versioned fingerprint of a configuration's serving identity."""
    canonical = json.dumps(serving_identity(cfg), sort_keys=True, separators=(",", ":"))
    return f"v1:{hashlib.sha256(canonical.encode()).hexdigest()[:16]}"


def stored_fingerprint(cfg_payload: dict) -> str:
    """Return the fingerprint of a stored configuration payload.

    The payload is validated through the current `DomynLLMSwarmConfig` first, so
    fields added later with defaults do not change the result. Validation runs
    on a copy because it edits its input in place.
    """
    return config_fingerprint(DomynLLMSwarmConfig.model_validate(copy.deepcopy(cfg_payload)))


def serving_diff(current: DomynLLMSwarmConfig, requested: DomynLLMSwarmConfig) -> list[str]:
    """List the serving fields that differ, one line each.

    Environment variables are reported by key only, never by value.
    """
    old = serving_identity(current)
    new = serving_identity(requested)
    lines: list[str] = []
    for field in old:
        if old[field] == new[field]:
            continue
        if field == "env":
            lines.extend(_env_diff(_env(current), _env(requested)))
        else:
            lines.append(f"{field}: {old[field]!r} -> {new[field]!r}")
    return lines


def _env_diff(old: dict[str, str], new: dict[str, str]) -> list[str]:
    lines = []
    for key in sorted(old.keys() | new.keys()):
        if key not in old:
            lines.append(f"env.{key}: added")
        elif key not in new:
            lines.append(f"env.{key}: removed")
        elif old[key] != new[key]:
            lines.append(f"env.{key}: changed")
    return lines
