# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import json
import logging
from typing import Any, Literal

import typer


# DTO for the view layer
@dataclass
class SwarmSummary:
    name: str
    backend: str  # "slurm" | "lepton" | ...
    phase: str  # str(ServingPhase) or best-effort string
    url: str | None = None
    http: int | str | None = None
    extra: dict[str, Any] | None = None


class _LazyLogger:
    """Logger proxy that avoids importing Rich logging during CLI discovery."""

    def __init__(self) -> None:
        self._logger: logging.Logger | None = None

    def _get(self) -> logging.Logger:
        if self._logger is None:
            from domyn_swarm.helpers.logger import setup_logger

            self._logger = setup_logger(__name__)
        return self._logger

    def __getattr__(self, name: str):
        return getattr(self._get(), name)


logger = _LazyLogger()
swarm_app = typer.Typer(help="List existing swarms with a compact status view.")


def _get_console():
    """Create the Rich console only for commands that render Rich output."""
    from rich.console import Console

    return Console()


def _iter_summaries(*, probe: bool) -> Iterable[SwarmSummary]:
    """
    Adapter from your state layer → SwarmSummary DTOs used by the renderer.
    Tries to be compatible with your current state manager.
    """
    # Lazy imports to avoid CLI import cost for non-list commands
    from domyn_swarm.core.state.state_manager import SwarmStateManager
    from domyn_swarm.core.swarm import DomynLLMSwarm
    from domyn_swarm.platform.protocols import ServingPhase

    records = SwarmStateManager.list_all()
    hidden_phases = {ServingPhase.FAILED, ServingPhase.STOPPED, ServingPhase.UNKNOWN}

    for rec in records:
        deployment_name = rec.get("deployment_name") or rec.get("name")
        if not deployment_name:
            continue
        name: str = rec.get("name", deployment_name)
        backend = rec.get("platform", "unknown").lower()

        url = rec.get("endpoint", "")
        phase = "UNPROBED" if not probe else ServingPhase.UNKNOWN.value
        http = None
        extra: dict[str, Any] | None = None

        if probe:
            try:
                # Load a live swarm and ask the serving backend for status
                swarm = DomynLLMSwarm.from_state(deployment_name=deployment_name)
                st = swarm.serving_status()
                if st.phase in hidden_phases:
                    continue  # skip dirty swarms
                phase = st.phase.value

                # Prefer URL from live status if available
                url = url or st.url
                if st.detail:
                    http = st.detail.get("http", None)
                    extra = {}
                    for k in ("rep", "lb", "raw_state"):
                        if k in st.detail:
                            extra[k] = st.detail[k]
            except Exception as e:
                logger.debug(f"Status probe failed for {name}: {e}")
                continue

        yield SwarmSummary(name=name, backend=backend, phase=phase, url=url, http=http, extra=extra)


@swarm_app.command("list")
def list_swarms(
    probe: bool = typer.Option(
        True,
        "--probe/--no-probe",
        help="Probe live status (HTTP/LB/etc.). Disable for faster listing.",
    ),
):
    """
    List all known swarms in a compact table (name, backend, phase, endpoint, notes).
    """
    from domyn_swarm.cli.tui.list_view import render_swarm_list

    console = _get_console()
    rows = list(_iter_summaries(probe=probe))
    if not rows:
        console.print("[yellow]No swarms found.[/]")
        raise typer.Exit(0)

    render_swarm_list(rows, console=console)


@swarm_app.command("describe")
def describe_swarm(
    name: str = typer.Argument(..., help="Name of the swarm to describe."),
    output: Literal["table", "yaml", "json"] = typer.Option(
        "table",
        "--output",
        "-o",
        case_sensitive=False,
        help="Output format: table (default), yaml, or json.",
    ),
):
    """
    Show a detailed, static description of a swarm from the local state.
    No live status probing (use `domyn-swarm status` for that).
    """
    import yaml

    from domyn_swarm.core.swarm import DomynLLMSwarm

    swarm = DomynLLMSwarm.from_state(deployment_name=name)

    backend = swarm.platform.lower()
    endpoint = swarm.endpoint or ""
    cfg = swarm.cfg
    data = cfg.model_dump(mode="json", by_alias=True, exclude_none=True)

    if output.lower() == "table":
        # Rich TUI view
        from domyn_swarm.cli.tui.describe_view import render_swarm_description

        console = _get_console()
        render_swarm_description(
            name=name,
            backend=backend,
            cfg=data,
            endpoint=endpoint,
            console=console,
        )
        return

    # Structured payload for non-TUI outputs
    payload = {
        "name": name,
        "backend": backend,
        "endpoint": endpoint,
        "config": data,
    }

    if output.lower() == "yaml":
        typer.echo(yaml.safe_dump(payload, sort_keys=False))
    elif output.lower() == "json":
        typer.echo(json.dumps(payload, indent=2))
    else:
        # Fallback to table if something odd sneaks in
        from domyn_swarm.cli.tui.describe_view import render_swarm_description

        console = _get_console()
        render_swarm_description(
            name=name,
            backend=backend,
            cfg=data,
            endpoint=endpoint,
            console=console,
        )
