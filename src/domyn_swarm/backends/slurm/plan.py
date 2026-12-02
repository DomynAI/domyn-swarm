# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from domyn_swarm.backends.slurm.compute import SlurmComputeBackend
from domyn_swarm.backends.slurm.driver import SlurmDriver
from domyn_swarm.backends.slurm.serving import SlurmServingBackend
from domyn_swarm.config.plan import DeploymentPlan
from domyn_swarm.config.slurm import SlurmConfig
from domyn_swarm.config.swarm import DomynLLMSwarmConfig
from domyn_swarm.platform.protocols import ServingHandle


def build_plan(cfg: DomynLLMSwarmConfig) -> DeploymentPlan:
    """Assemble the Slurm deployment plan."""
    backend = cfg.backend
    assert isinstance(backend, SlurmConfig)
    driver = SlurmDriver(cfg=cfg)
    serving = SlurmServingBackend(cfg=backend, driver=driver)

    def _make_compute(handle: ServingHandle) -> SlurmComputeBackend:
        """Build the Slurm compute backend from a ready serving handle."""
        lb_jobid = handle.meta.get("lb_jobid")
        lb_node = handle.meta.get("lb_node")
        if not lb_jobid or not lb_node:
            raise RuntimeError(
                "Slurm serving handle is missing load-balancer metadata "
                f"(lb_jobid={lb_jobid!r}, lb_node={lb_node!r}); the endpoint "
                "is not ready."
            )
        return SlurmComputeBackend(cfg=backend, lb_jobid=lb_jobid, lb_node=lb_node)

    def _validate_handle(handle: ServingHandle) -> None:
        """Reject a handle the Slurm serving backend could not query.

        ``SlurmServingBackend.status()`` subscripts ``meta["jobid"]`` and
        ``meta["lb_jobid"]`` directly, so a handle without them -- a state
        record written before the jobs existed, say -- would blow up with a
        bare KeyError deep inside ``status()`` instead of here. ``lb_node``
        is not required: it appears only once the endpoint is ready.
        """
        if handle.meta.get("jobid") is None or handle.meta.get("lb_jobid") is None:
            raise ValueError("State file does not contain valid job IDs")

    serving_spec = backend.model_dump(exclude_none=True) | cfg.model_dump(
        include={
            "replicas",
            "nodes",
            "gpus_per_replica",
            "gpus_per_node",
            "replicas_per_node",
        },
        exclude_none=True,
    )

    return DeploymentPlan(
        name_hint="slurm",
        serving=serving,
        compute=None,
        compute_factory=_make_compute,
        handle_validator=_validate_handle,
        serving_spec=serving_spec,
        job_resources={},
        extras={},
        platform="slurm",
    )
