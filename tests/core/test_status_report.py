# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from domyn_swarm.config.slurm import SlurmConfig, SlurmEndpointConfig
from domyn_swarm.config.swarm import DomynLLMSwarmConfig
from domyn_swarm.core.state.state_manager import SwarmStateManager
from domyn_swarm.core.status_report import (
    StatusInputs,
    build_status_payload,
    collect_status_inputs,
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
        "base_name",
        "fingerprint",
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
    assert payload["errors"] is None
    assert payload["base_name"] == "fake"
    assert payload["fingerprint"].startswith("v1:")


def test_router_type_is_none_for_non_slurm_backend() -> None:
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


def _payload(swarm: DomynLLMSwarm, inputs: StatusInputs) -> dict:
    return build_status_payload("fake-1", swarm, inputs)


def test_expires_at_prefers_scheduler_end_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    created = datetime(2026, 12, 23, 0, 0, tzinfo=UTC)
    monkeypatch.setattr(SwarmStateManager, "get_creation_dt", classmethod(lambda cls, n: created))
    swarm = _swarm(tmp_path)
    end = datetime(2026, 12, 24, 9, 0, tzinfo=UTC)

    payload = _payload(swarm, StatusInputs(None, None, [], [], scheduler_end_time=end))

    assert payload["expires_at"] == "2026-12-24T09:00:00+00:00"


def test_expires_at_falls_back_to_time_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    created = datetime(2026, 12, 23, 0, 0, tzinfo=UTC)
    monkeypatch.setattr(SwarmStateManager, "get_creation_dt", classmethod(lambda cls, n: created))
    swarm = _swarm(tmp_path)
    swarm.cfg.backend.time_limit = "2:00:00"

    payload = _payload(swarm, StatusInputs(None, None, [], []))

    assert payload["expires_at"] == "2026-12-23T02:00:00+00:00"


def test_expires_at_falls_back_to_shorter_lb_wall_time(tmp_path: Path, monkeypatch):
    created = datetime(2026, 12, 23, 0, 0, tzinfo=UTC)
    monkeypatch.setattr(SwarmStateManager, "get_creation_dt", classmethod(lambda cls, n: created))
    swarm = _swarm(tmp_path)
    swarm.cfg.backend.time_limit = "4-00:00:00"

    payload = _payload(swarm, StatusInputs(None, None, [], []))

    assert payload["expires_at"] == "2026-12-24T00:00:00+00:00"


def test_expires_at_falls_back_to_time_limit_when_colocated(tmp_path: Path, monkeypatch):
    created = datetime(2026, 12, 23, 0, 0, tzinfo=UTC)
    monkeypatch.setattr(SwarmStateManager, "get_creation_dt", classmethod(lambda cls, n: created))
    swarm = _swarm(tmp_path)
    swarm.cfg.backend.time_limit = "4-00:00:00"
    swarm.cfg.backend.endpoint.colocate = True

    payload = _payload(swarm, StatusInputs(None, None, [], []))

    assert payload["expires_at"] == "2026-12-27T00:00:00+00:00"


@pytest.fixture
def collect_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    swarm = _swarm(tmp_path)
    monkeypatch.setattr(DomynLLMSwarm, "status", lambda self: None)
    monkeypatch.setattr("domyn_swarm.runtime.status.read_swarm_summary", lambda *a, **k: None)
    monkeypatch.setattr("domyn_swarm.runtime.status.read_replica_statuses", lambda *a, **k: [])
    return swarm


def _set_end_times(monkeypatch: pytest.MonkeyPatch, end_times: dict):
    from domyn_swarm.backends.slurm.driver import SlurmDriver

    monkeypatch.setattr(SlurmDriver, "get_job_end_time", lambda self, jobid: end_times[jobid])


def test_collect_uses_earliest_end_time(collect_env, monkeypatch: pytest.MonkeyPatch):
    swarm = collect_env
    swarm.serving_handle.meta.update({"jobid": 1, "lb_jobid": 2})
    early = datetime(2026, 12, 24, 9, 0, tzinfo=UTC)
    late = datetime(2026, 12, 25, 9, 0, tzinfo=UTC)
    _set_end_times(monkeypatch, {1: late, 2: early})

    inputs = collect_status_inputs(swarm, "fake-1")

    assert inputs.scheduler_end_time == early
    assert inputs.errors == []


def test_collect_end_time_is_none_when_one_job_unknown(collect_env, monkeypatch):
    swarm = collect_env
    swarm.serving_handle.meta.update({"jobid": 1, "lb_jobid": 2})
    _set_end_times(monkeypatch, {1: datetime(2026, 12, 24, 9, 0, tzinfo=UTC), 2: None})

    assert collect_status_inputs(swarm, "fake-1").scheduler_end_time is None


def test_collect_records_end_time_failure(collect_env, monkeypatch):
    from domyn_swarm.backends.slurm.driver import SlurmDriver

    def _boom(self, jobid):
        raise RuntimeError("squeue down")

    monkeypatch.setattr(SlurmDriver, "get_job_end_time", _boom)

    inputs = collect_status_inputs(collect_env, "fake-1")

    assert inputs.scheduler_end_time is None
    assert inputs.errors == ["scheduler_end_time: squeue down"]


def test_collect_skips_end_time_for_non_slurm(collect_env, monkeypatch):
    from domyn_swarm.backends.slurm.driver import SlurmDriver

    def _boom(self, jobid):
        raise AssertionError("must not be called")

    monkeypatch.setattr(SlurmDriver, "get_job_end_time", _boom)
    monkeypatch.setattr(DomynLLMSwarm, "platform", property(lambda self: "lepton"))

    inputs = collect_status_inputs(collect_env, "fake-1")

    assert inputs.scheduler_end_time is None
    assert inputs.errors == []
