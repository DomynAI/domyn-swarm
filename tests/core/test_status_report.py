# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from datetime import timedelta
from pathlib import Path

import pytest

from domyn_swarm.config.slurm import SlurmConfig, SlurmEndpointConfig
from domyn_swarm.config.swarm import DomynLLMSwarmConfig
from domyn_swarm.core.state.state_manager import SwarmStateManager
from domyn_swarm.core.status_report import (
    StatusInputs,
    build_status_payload,
    parse_slurm_time_limit,
    router_type,
)
from domyn_swarm.core.swarm import DomynLLMSwarm
from domyn_swarm.platform.protocols import ServingHandle, ServingPhase, ServingStatus


def _swarm(tmp_path: Path) -> DomynLLMSwarm:
    cfg = DomynLLMSwarmConfig(
        name="fake",
        hf_home=".",
        model="m",
        image="/path/to/vllm.sif",
        replicas=1,
        gpus_per_node=1,
        gpus_per_replica=1,
        replicas_per_node=1,
        nodes=1,
        port=1000,
        cpus_per_task=2,
        mem_per_cpu="1GB",
        wait_endpoint_s=1200,
        home_directory=tmp_path,
        backend=SlurmConfig(
            type="slurm",
            partition="p",
            account="a",
            qos="q",
            requires_ray=False,
            endpoint=SlurmEndpointConfig(
                cpus_per_task=1,
                nginx_image="/path/to/vllm.sif",
                mem="1GB",
                threads_per_core=1,
                wall_time="24:00:00",
                enable_proxy_buffering=True,
                nginx_timeout="60s",
            ),
        ),
    )
    return DomynLLMSwarm(
        name="swarm",
        cfg=cfg,
        serving_handle=ServingHandle(id="1", url="http://lb:9000", meta={"jobid": 1}),
        endpoint="http://lb:9000",
        delete_on_exit=True,
    )


def test_payload_matches_schema_v1_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(SwarmStateManager, "get_creation_dt", classmethod(lambda cls, n: None))
    swarm = _swarm(tmp_path)

    payload = build_status_payload(
        "fake-1",
        swarm,
        StatusInputs(ServingStatus(phase=ServingPhase.RUNNING, url="http://lb:9000"), None, [], []),
    )

    assert set(payload) == {
        "schema_version",
        "name",
        "backend",
        "phase",
        "state",
        "ready",
        "endpoint",
        "started_at",
        "expires_at",
        "replicas",
        "slurm_jobs",
        "detail",
        "errors",
    }
    assert payload["ready"] is True
    assert payload["endpoint"] == "http://lb:9000"


def test_router_type_is_none_for_non_slurm_backend(tmp_path: Path) -> None:
    class _Cfg:
        backend = object()

    class _Swarm:
        cfg = _Cfg()

    assert router_type(_Swarm()) is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("30", timedelta(minutes=30)),
        ("5:30", timedelta(minutes=5, seconds=30)),
        ("2:00:00", timedelta(hours=2)),
        ("1-12", timedelta(days=1, hours=12)),
        ("1-12:30", timedelta(days=1, hours=12, minutes=30)),
        ("1-12:30:15", timedelta(days=1, hours=12, minutes=30, seconds=15)),
        ("abc", None),
        ("", None),
    ],
)
def test_parse_slurm_time_limit(value: str, expected: timedelta | None) -> None:
    assert parse_slurm_time_limit(value) == expected
