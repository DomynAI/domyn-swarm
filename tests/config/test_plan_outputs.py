# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

import importlib.util

import pytest

from domyn_swarm.config.lepton import LeptonConfig
from domyn_swarm.config.slurm import SlurmConfig, SlurmEndpointConfig
from domyn_swarm.config.swarm import DomynLLMSwarmConfig
from domyn_swarm.deploy.plans import build_plan


def test_slurm_plan_output_consistency():
    backend = SlurmConfig(
        type="slurm",
        partition="debug",
        account="acct",
        qos="normal",
        endpoint=SlurmEndpointConfig(nginx_image="nginx:latest"),
    )
    cfg = DomynLLMSwarmConfig.model_construct(
        backend=backend,
        replicas=2,
        image="/path/to/vllm.sif",
        nodes=1,
        gpus_per_node=4,
        gpus_per_replica=1,
        replicas_per_node=2,
        env={"EXAMPLE": "shared"},
    )
    plan = build_plan(cfg)

    assert plan.platform == "slurm"
    assert isinstance(plan.serving_spec, dict)
    assert isinstance(plan.job_resources, dict)
    assert isinstance(plan.extras, dict)
    assert plan.shared_env == {"EXAMPLE": "shared"}
    assert plan.serving_spec["replicas"] == 2
    assert plan.serving_spec["gpus_per_replica"] == 1


@pytest.mark.skipif(
    importlib.util.find_spec("leptonai") is None, reason="leptonai does not support Python 3.14"
)
def test_lepton_plan_output_consistency():
    backend = LeptonConfig(type="lepton", workspace_id="ws-123")
    cfg = DomynLLMSwarmConfig.model_construct(
        backend=backend,
        replicas=1,
        image="",
        model="mistral",
        port=8000,
        gpus_per_replica=1,
        args="",
    )
    plan = build_plan(cfg)

    assert plan.platform == "lepton"
    assert isinstance(plan.serving_spec, dict)
    assert isinstance(plan.job_resources, dict)
    assert isinstance(plan.extras, dict)
    assert isinstance(plan.shared_env, dict)
    assert plan.extras.get("workspace_id") == "ws-123"
    assert plan.image == backend.job.image
