# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""Custom exceptions."""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class PathProblem:
    """A config field pointing at a path that cannot be used.

    Attributes:
        field: Dotted config key, e.g. ``backend.endpoint.nginx_image``.
        value: The path after environment-variable and ``~`` expansion.
        reason: Why the path is unusable, in user-facing wording.
        hint: Optional extra context, such as the deepest existing ancestor.
    """

    field: str
    value: str
    reason: str
    hint: str | None = None


class DomynSwarmError(Exception):
    """Base class for all custom exceptions.

    Useful to catch all of them.
    """


class JobNotFoundError(DomynSwarmError):
    """Job ID not found in the DB."""

    def __init__(self, deployment_name: str):
        """Raise the JobNotFoundError.

        Args:
            deployment_name (str): Name of the job not found in the DB.
        """
        msg = f"Job '{deployment_name}' not found."
        super().__init__(msg)


class SwarmConfigPathError(DomynSwarmError):
    """One or more config fields point at paths that cannot be used."""

    def __init__(self, problems: Sequence[PathProblem]):
        """Raise the SwarmConfigPathError.

        Args:
            problems (Sequence[PathProblem]): The unusable paths found while
                checking the config, in config order.
        """
        self.problems = list(problems)
        super().__init__(self.report())

    def report(self, *, source: str | None = None) -> str:
        """Render the problems as a plain-ASCII terminal report.

        Args:
            source: Name of the config file the paths came from, when known.

        Returns:
            A multi-line report with no trailing newline.
        """
        count = len(self.problems)
        subject = "path" if count == 1 else "paths"
        origin = f" in {source}" if source else ""
        lines = [f"Config check failed: {count} {subject}{origin} cannot be used", ""]

        for problem in self.problems:
            lines.append(f"  {problem.field}")
            lines.append(f"      {problem.value}")
            detail = f"      -> {problem.reason}"
            if problem.hint:
                detail += f" ({problem.hint})"
            lines.append(detail)
            lines.append("")

        lines.append(
            "Nothing was submitted. Fix the paths above, or pass --skip-preflight to launch anyway."
        )
        return "\n".join(lines)
