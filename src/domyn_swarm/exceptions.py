# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""Custom exceptions."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta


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


class NoQualifyingDeploymentError(DomynSwarmError):
    """No deployment of a base name is ready, long-lived and matching enough.

    Attributes:
        base_name: The base name that was looked up.
        reasons: Deployment name to the reason it was rejected.
    """

    def __init__(self, base_name: str, reasons: dict[str, str]):
        self.base_name = base_name
        self.reasons = dict(reasons)
        lines = [f"No deployment of '{base_name}' qualifies"]
        lines.extend(f"  {name}: {reason}" for name, reason in self.reasons.items())
        super().__init__("\n".join(lines))


class AmbiguousDeploymentError(DomynSwarmError):
    """Qualifying deployments of a base name have more than one fingerprint.

    Attributes:
        base_name: The base name that was looked up.
        fingerprints: Fingerprint to the names of the deployments that carry it.
    """

    def __init__(self, base_name: str, fingerprints: dict[str, list[str]]):
        self.base_name = base_name
        self.fingerprints = {fp: list(names) for fp, names in fingerprints.items()}
        lines = [f"Deployments of '{base_name}' have more than one fingerprint; pass a fingerprint"]
        lines.extend(f"  {fp}: {', '.join(names)}" for fp, names in self.fingerprints.items())
        super().__init__("\n".join(lines))


class ConfigMismatchError(DomynSwarmError):
    """A live deployment of the base name serves a different configuration.

    Attributes:
        deployment: Name of the live deployment that differs.
        diff: Serving fields that differ, one line each.
    """

    def __init__(self, deployment: str, diff: list[str]):
        self.deployment = deployment
        self.diff = list(diff)
        lines = [f"Live deployment '{deployment}' serves a different configuration:"]
        lines.extend(f"  {line}" for line in self.diff)
        super().__init__("\n".join(lines))


class MinTtlTooLongError(DomynSwarmError):
    """The requested minimum lifetime exceeds the Slurm lifetime of a deployment.

    The lifetime is the shorter of the replica job's `time_limit` and the
    load-balancer job's `endpoint.wall_time`.

    Attributes:
        min_ttl: Requested minimum remaining lifetime.
        lifetime: Parsed Slurm lifetime of the configuration.
        time_limit: Configured `time_limit` of the replica job.
        wall_time: Configured `endpoint.wall_time` of the load-balancer job, or
            `None` when the load balancer runs inside the replica job.
    """

    def __init__(
        self,
        min_ttl: timedelta,
        lifetime: timedelta,
        *,
        time_limit: str,
        wall_time: str | None = None,
    ):
        self.min_ttl = min_ttl
        self.lifetime = lifetime
        self.time_limit = time_limit
        self.wall_time = wall_time
        limits = f"time_limit {time_limit}"
        if wall_time is not None:
            limits += f", endpoint wall_time {wall_time}"
        super().__init__(
            f"min_ttl {min_ttl} exceeds the Slurm lifetime {lifetime} ({limits}); "
            "no deployment can qualify"
        )
