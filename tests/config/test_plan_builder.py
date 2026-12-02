# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pytest

from domyn_swarm.config.plan import DeploymentPlan
from domyn_swarm.deploy.plans import build_plan


def test_plan_normalizes_missing_fields():
    plan = DeploymentPlan(
        name_hint="stub",
        serving=object(),
        compute=object(),
        serving_spec=None,  # type: ignore[arg-type]
        job_resources=None,  # type: ignore[arg-type]
        extras=None,  # type: ignore[arg-type]
        shared_env=None,  # type: ignore[arg-type]
        platform="slurm",
    )
    assert plan.serving_spec == {}
    assert plan.context(Path("/example"), 30).job_resources == {}
    assert plan.extras == {}
    assert plan.shared_env == {}


def test_plan_merges_cfg_env():
    plan = DeploymentPlan(
        name_hint="stub",
        serving=object(),
        compute=object(),
        serving_spec={},
        job_resources={},
        extras={},
        shared_env={"A": "B"},
        platform="slurm",
    )
    out = plan.with_swarm_defaults({"A": "override", "C": "D"}, None)

    assert out.shared_env == {"A": "override", "C": "D"}
    assert plan.shared_env == {"A": "B"}


def test_plan_defaults_image_from_backend_job():
    plan = DeploymentPlan(
        name_hint="stub",
        serving=object(),
        compute=object(),
        serving_spec={},
        job_resources={},
        extras={},
        platform="slurm",
    )
    assert plan.with_swarm_defaults(None, "repo/image:tag").image == "repo/image:tag"


def test_plan_preserves_job_resources():
    plan = DeploymentPlan(
        name_hint="stub",
        serving=object(),
        compute=object(),
        serving_spec={},
        job_resources={"cpu": 4},
        extras={},
        platform="slurm",
    )
    assert plan.context(Path("/example"), 30).job_resources == {"cpu": 4}


def test_plan_requires_backend():
    cfg = SimpleNamespace(backend=None)

    with pytest.raises(ValueError, match="At least one backend"):
        build_plan(cfg)
