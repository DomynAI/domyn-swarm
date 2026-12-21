# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""Shared CLI rendering for errors that deserve a report rather than a traceback."""

from __future__ import annotations

from collections.abc import Iterator
import contextlib
from enum import IntEnum

import typer


class ExitCode(IntEnum):
    """Process exit statuses of the deployment commands."""

    DEPLOY_FAILED = 1
    CONFIG_ERROR = 2
    NO_MATCH = 3


@contextlib.contextmanager
def exit_on_config_path_error(*, source: str | None = None) -> Iterator[None]:
    """Turn a :class:`SwarmConfigPathError` into a report and a clean exit.

    Every command that builds a swarm from a YAML file inherits the path check
    in ``DomynLLMSwarm.__enter__``, and would otherwise show a traceback.

    Args:
        source: Name of the config file being deployed, when known.

    Yields:
        None.

    Raises:
        typer.Exit: With :attr:`ExitCode.CONFIG_ERROR` when a path is unusable.
    """
    from domyn_swarm.exceptions import SwarmConfigPathError

    try:
        yield
    except SwarmConfigPathError as exc:
        typer.echo(exc.report(source=source), err=True)
        raise typer.Exit(code=ExitCode.CONFIG_ERROR) from exc
