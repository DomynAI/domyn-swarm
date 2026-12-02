# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from domyn_swarm.platform.protocols import ComputeBackend, ServingBackend, ServingHandle


@dataclass
class DeploymentContext:
    """Normalized deployment context shared across serving + compute."""

    serving_spec: dict = field(default_factory=dict)
    job_resources: dict | None = None
    extras: dict = field(default_factory=dict)
    timeout_s: int | None = None
    shared_env: dict[str, str] = field(default_factory=dict)
    image: str | None = None


@dataclass
class DeploymentPlan:
    """A fully constructed (serving, compute) pair plus per-backend specs.

    Attributes:
        compute: The compute backend, when it can be built without a live
            serving endpoint. ``None`` for platforms whose compute backend
            depends on the handle (Slurm needs ``lb_jobid``/``lb_node``).
        compute_factory: Builds the compute backend from a ready
            :class:`ServingHandle`. Takes precedence over ``compute``.
        platform: Platform identifier, matching ``cfg.backend.type``.
        handle_validator: Checks that a handle carries everything this
            platform's backends need. ``None`` means the platform imposes no
            requirements beyond what the backends themselves check.
    """

    name_hint: str
    serving: ServingBackend
    compute: ComputeBackend | None
    serving_spec: dict
    job_resources: dict
    extras: dict
    shared_env: dict[str, str] = field(default_factory=dict)
    image: str | None = None
    timeout_s: int | None = None
    platform: str = "slurm"
    compute_factory: Callable[[ServingHandle], ComputeBackend] | None = None
    handle_validator: Callable[[ServingHandle], None] | None = None

    def __post_init__(self) -> None:
        if self.serving_spec is None:
            self.serving_spec = {}
        if self.job_resources is None:
            self.job_resources = {}
        if self.extras is None:
            self.extras = {}
        if self.shared_env is None:
            self.shared_env = {}

    def with_swarm_defaults(
        self, env: dict[str, str] | None, job_image: str | None
    ) -> "DeploymentPlan":
        """Apply swarm environment overrides and use the job image as a fallback."""
        return replace(
            self,
            shared_env=self.shared_env | (env or {}),
            image=self.image if self.image is not None else job_image,
        )

    def context(self, swarm_dir: Path, default_timeout_s: int) -> DeploymentContext:
        """Create the deployment context for a specific swarm directory."""
        return DeploymentContext(
            serving_spec=dict(self.serving_spec, swarm_directory=swarm_dir),
            job_resources=self.job_resources,
            extras=self.extras | {"swarm_directory": str(swarm_dir)},
            timeout_s=self.timeout_s or default_timeout_s,
            shared_env=self.shared_env,
            image=self.image,
        )

    def validate_serving_handle(self, handle: ServingHandle) -> None:
        """Check that a serving handle is usable by this platform's backends.

        Called when adopting a handle that was not produced in this process --
        typically one rehydrated from the state DB -- so an incomplete record
        fails with a clear message instead of a stray ``KeyError`` from inside
        a backend later on. Platforms without extra requirements supply no
        validator and everything passes.

        Args:
            handle: The handle about to be adopted.

        Raises:
            ValueError: If the handle is missing metadata this platform needs.
        """
        if self.handle_validator is not None:
            self.handle_validator(handle)

    def make_compute_backend(self, handle: ServingHandle) -> ComputeBackend:
        """Return the compute backend for a ready serving endpoint.

        Args:
            handle: The handle returned once the serving endpoint is ready.

        Returns:
            The compute backend to submit jobs against this endpoint.

        Raises:
            RuntimeError: If the platform supplies neither a factory nor a
                plan-time compute backend.
        """
        if self.compute_factory is not None:
            return self.compute_factory(handle)
        if self.compute is not None:
            return self.compute
        raise RuntimeError(
            f"Platform {self.platform!r} supplies no compute backend: its build_plan() "
            "must set either `compute` or `compute_factory`."
        )
