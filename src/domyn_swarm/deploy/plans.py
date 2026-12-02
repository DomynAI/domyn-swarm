# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from typing import assert_never

from domyn_swarm.config.lepton import LeptonConfig
from domyn_swarm.config.plan import DeploymentPlan
from domyn_swarm.config.slurm import SlurmConfig
from domyn_swarm.config.swarm import DomynLLMSwarmConfig


def build_plan(cfg: DomynLLMSwarmConfig) -> DeploymentPlan:
    """Assemble the selected platform and apply shared swarm defaults."""
    match cfg.backend:
        case SlurmConfig():
            from domyn_swarm.backends.slurm import build_plan as build_slurm_plan

            plan = build_slurm_plan(cfg)
            job_image = None
        case LeptonConfig() as backend:
            from domyn_swarm.backends.lepton import build_plan as build_lepton_plan

            plan = build_lepton_plan(cfg)
            job_image = backend.job.image
        case None:
            raise ValueError("At least one backend must be configured")
        case _ as backend:
            assert_never(backend)
    return plan.with_swarm_defaults(cfg.env, job_image)
