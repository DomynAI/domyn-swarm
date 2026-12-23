# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

import secrets
import string

from domyn_swarm.backends.lepton.compute import LeptonComputeBackend
from domyn_swarm.backends.lepton.serving import LeptonServingBackend
from domyn_swarm.config.lepton import LeptonConfig
from domyn_swarm.config.plan import DeploymentPlan
from domyn_swarm.config.swarm import DomynLLMSwarmConfig
from domyn_swarm.utils.imports import _require_lepton

# Upstream llama.cpp images keep the binary in /app, which is not on PATH.
_LLAMA_SERVER_LAUNCHER = 'exec "$(command -v llama-server || echo /app/llama-server)" "$@"'


def _serving_command(cfg: DomynLLMSwarmConfig) -> list[str]:
    if cfg.engine == "llama_cpp":
        return [
            "sh",
            "-c",
            _LLAMA_SERVER_LAUNCHER,
            "llama-server",
            "-m",
            cfg.model,
            "--host",
            "0.0.0.0",
            "--port",
            str(cfg.port),
            *cfg.args.split(),
        ]
    return [
        "vllm",
        "serve",
        cfg.model,
        "--host",
        "0.0.0.0",
        "--port",
        str(cfg.port),
        "--tensor-parallel-size",
        str(cfg.gpus_per_replica),
        *cfg.args.split(),
    ]


def build_plan(cfg: DomynLLMSwarmConfig) -> DeploymentPlan:
    """Assemble the Lepton deployment plan."""
    backend = cfg.backend
    assert isinstance(backend, LeptonConfig)
    _require_lepton()
    from leptonai.api.v1.types.affinity import LeptonResourceAffinity
    from leptonai.api.v1.types.deployment import (
        EnvVar,
        LeptonContainer,
        LeptonDeploymentUserSpec,
        ResourceRequirement,
        TokenVar,
    )
    from leptonai.api.v1.types.job import LeptonJobUserSpec

    serving = LeptonServingBackend(workspace=backend.workspace_id)
    compute = LeptonComputeBackend(workspace=backend.workspace_id)

    api_token = None
    if not backend.endpoint.api_token_secret_name:
        api_token = "".join(secrets.choice(string.ascii_letters + string.digits) for _ in range(32))

    requirement = ResourceRequirement(
        min_replicas=cfg.replicas,
        max_replicas=cfg.replicas,
        resource_shape=backend.endpoint.resource_shape,
        affinity=LeptonResourceAffinity(
            allowed_dedicated_node_groups=backend.endpoint.allowed_dedicated_node_groups,
            allowed_nodes_in_node_group=backend.endpoint.allowed_nodes or None,
        ),
    )
    serving_container = LeptonContainer(
        image=str(cfg.image) if cfg.image else backend.endpoint.image,
        command=_serving_command(cfg),
    )
    serving_spec = LeptonDeploymentUserSpec(
        container=serving_container,
        resource_requirement=requirement,
        mounts=backend.endpoint.mounts,
        envs=[
            EnvVar(name=k, value=v) for k, v in (backend.env | backend.endpoint.env or {}).items()
        ],
        api_tokens=[TokenVar(value=api_token)],
        image_pull_secrets=backend.endpoint.image_pull_secrets,
    ).model_dump(exclude_none=True, by_alias=True)

    job_resources = LeptonJobUserSpec(
        resource_shape=backend.job.resource_shape,
        affinity=LeptonResourceAffinity(
            allowed_dedicated_node_groups=backend.job.allowed_dedicated_node_groups,
            allowed_nodes_in_node_group=backend.job.allowed_nodes or None,
        ),
        mounts=backend.job.mounts,
        envs=[EnvVar(name=k, value=v) for k, v in (backend.env | backend.job.env or {}).items()],
        image_pull_secrets=backend.job.image_pull_secrets,
    ).model_dump(by_alias=True)

    return DeploymentPlan(
        name_hint=f"lepton-{backend.workspace_id}",
        serving=serving,
        compute=compute,
        serving_spec=serving_spec,
        job_resources=job_resources,
        extras={"workspace_id": backend.workspace_id, "api_token": api_token},
        platform="lepton",
    )
