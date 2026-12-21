# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from datetime import UTC, datetime, timedelta
import functools
import importlib.util
import threading
import time
from unittest.mock import MagicMock

import pytest

from domyn_swarm.config.lepton import LeptonConfig
from domyn_swarm.config.slurm import SlurmConfig, SlurmEndpointConfig
from domyn_swarm.config.swarm import DomynLLMSwarmConfig
from domyn_swarm.core import resolve
from domyn_swarm.core.fingerprint import config_fingerprint
from domyn_swarm.core.state.lock import deployment_lock
from domyn_swarm.core.swarm import DomynLLMSwarm
from domyn_swarm.exceptions import ConfigMismatchError, MinTtlTooLongError


def _cfg(
    tmp_path,
    *,
    model: str = "b",
    time_limit: str = "4-00:00:00",
    wall_time: str = "5-00:00:00",
    colocate: bool = False,
) -> DomynLLMSwarmConfig:
    return DomynLLMSwarmConfig(
        name="judge",
        hf_home=".",
        model=model,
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
            time_limit=time_limit,
            endpoint=SlurmEndpointConfig(
                cpus_per_task=1,
                nginx_image="/path/to/vllm.sif",
                mem="1GB",
                threads_per_core=1,
                wall_time=wall_time,
                enable_proxy_buffering=True,
                nginx_timeout="60s",
                colocate=colocate,
            ),
        ),
    )


def _existing(
    cfg: DomynLLMSwarmConfig,
    name: str,
    *,
    phase: str = "RUNNING",
    ready: bool = True,
    expires_in: timedelta | None = timedelta(days=4),
    failed_replicas: int | None = None,
) -> tuple[MagicMock, dict]:
    swarm = MagicMock(name=name, cfg=cfg)
    swarm.name = name
    expires_at = (datetime.now(UTC) + expires_in).isoformat() if expires_in else None
    payload = {
        "name": name,
        "phase": phase,
        "ready": ready,
        "expires_at": expires_at,
        "started_at": "2026-12-20T00:00:00+00:00",
        "fingerprint": config_fingerprint(cfg),
    }
    if failed_replicas is not None:
        payload["replicas"] = {"summary": {"failed": failed_replicas}}
    return swarm, payload


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("DOMYN_SWARM_HOME", str(tmp_path))
    return tmp_path


@pytest.fixture
def live(monkeypatch) -> MagicMock:
    stub = MagicMock(return_value=[])
    monkeypatch.setattr(resolve, "live_payloads", stub)
    return stub


@pytest.fixture
def submit(monkeypatch) -> MagicMock:
    stub = MagicMock()
    monkeypatch.setattr(DomynLLMSwarm, "_submit", stub)
    return stub


@pytest.fixture
def await_ready(monkeypatch) -> MagicMock:
    stub = MagicMock()
    monkeypatch.setattr(DomynLLMSwarm, "_await_ready", stub)
    return stub


def test_reuses_ready_match(tmp_path, live, submit, await_ready):
    cfg = _cfg(tmp_path)
    swarm, payload = _existing(cfg, "judge-a")
    live.return_value = [(swarm, payload)]

    result = DomynLLMSwarm.ensure(cfg)

    assert result.reused is True
    assert result.swarm is swarm
    submit.assert_not_called()
    swarm._await_ready.assert_not_called()


def test_reused_ready_swarm_is_not_torn_down(tmp_path, live, submit, await_ready):
    cfg = _cfg(tmp_path)
    swarm, payload = _existing(cfg, "judge-a")
    live.return_value = [(swarm, payload)]

    DomynLLMSwarm.ensure(cfg, min_ttl=timedelta(hours=1))

    swarm.down.assert_not_called()
    swarm.cleanup.assert_not_called()


def test_deploys_when_min_ttl_not_met(tmp_path, live, submit, await_ready):
    cfg = _cfg(tmp_path)
    old, payload = _existing(cfg, "judge-a", expires_in=timedelta(hours=10))
    live.return_value = [(old, payload)]

    result = DomynLLMSwarm.ensure(cfg, min_ttl=timedelta(hours=72))

    assert result.reused is False
    assert result.swarm is not old
    submit.assert_called_once_with()
    await_ready.assert_called_once_with()
    old.down.assert_not_called()
    old.cleanup.assert_not_called()


def test_submission_is_logged_with_the_deployment_name(tmp_path, live, submit, await_ready, capsys):
    result = DomynLLMSwarm.ensure(_cfg(tmp_path))

    assert f"Submitted deployment {result.swarm.name}" in capsys.readouterr().err


def test_mismatch_raises_with_diff(tmp_path, live, submit, await_ready):
    other, payload = _existing(_cfg(tmp_path, model="a"), "judge-a")
    live.return_value = [(other, payload)]

    with pytest.raises(ConfigMismatchError) as e:
        DomynLLMSwarm.ensure(_cfg(tmp_path, model="b"))

    assert e.value.deployment == "judge-a"
    assert e.value.diff == ["model: 'a' -> 'b'"]
    submit.assert_not_called()


@pytest.mark.parametrize("phase", ["FAILED", "STOPPED", "UNKNOWN"])
def test_stopped_mismatch_is_ignored(tmp_path, live, submit, await_ready, phase):
    other, payload = _existing(_cfg(tmp_path, model="a"), "judge-a", phase=phase, ready=False)
    live.return_value = [(other, payload)]

    result = DomynLLMSwarm.ensure(_cfg(tmp_path, model="b"))

    assert result.reused is False
    submit.assert_called_once_with()


@pytest.mark.parametrize("phase", ["PENDING", "INITIALIZING"])
def test_waits_on_pending_match(tmp_path, live, submit, await_ready, phase):
    cfg = _cfg(tmp_path)
    pending, payload = _existing(cfg, "judge-a", phase=phase, ready=False)
    live.return_value = [(pending, payload)]

    result = DomynLLMSwarm.ensure(cfg, min_ttl=timedelta(hours=72))

    assert result.reused is True
    assert result.swarm is pending
    pending._await_ready.assert_called_once_with(cleanup_on_failure=False)
    submit.assert_not_called()


@pytest.mark.parametrize("failed_replicas", [None, 0])
def test_running_match_still_loading_replicas_is_awaited(
    tmp_path, live, submit, await_ready, failed_replicas
):
    cfg = _cfg(tmp_path)
    loading, payload = _existing(
        cfg, "judge-a", phase="RUNNING", ready=False, failed_replicas=failed_replicas
    )
    live.return_value = [(loading, payload)]

    result = DomynLLMSwarm.ensure(cfg)

    assert result.reused is True
    assert result.swarm is loading
    loading._await_ready.assert_called_once_with(cleanup_on_failure=False)
    submit.assert_not_called()


def test_running_match_loading_past_its_expiry_bound_is_not_awaited(
    tmp_path, live, submit, await_ready
):
    cfg = _cfg(tmp_path)
    loading, payload = _existing(
        cfg, "judge-a", phase="RUNNING", ready=False, expires_in=timedelta(hours=10)
    )
    live.return_value = [(loading, payload)]

    result = DomynLLMSwarm.ensure(cfg, min_ttl=timedelta(hours=72))

    assert result.reused is False
    loading._await_ready.assert_not_called()
    submit.assert_called_once_with()


def test_degraded_running_match_is_neither_reused_nor_awaited(tmp_path, live, submit, await_ready):
    cfg = _cfg(tmp_path)
    degraded, payload = _existing(cfg, "judge-a", phase="RUNNING", ready=False, failed_replicas=1)
    live.return_value = [(degraded, payload)]

    result = DomynLLMSwarm.ensure(cfg)

    assert result.reused is False
    assert result.swarm is not degraded
    degraded._await_ready.assert_not_called()
    submit.assert_called_once_with()


def test_degraded_running_mismatch_still_raises(tmp_path, live, submit, await_ready):
    other, payload = _existing(_cfg(tmp_path, model="a"), "judge-a", phase="RUNNING", ready=False)
    live.return_value = [(other, payload)]

    with pytest.raises(ConfigMismatchError):
        DomynLLMSwarm.ensure(_cfg(tmp_path, model="b"))

    submit.assert_not_called()


def test_pending_match_with_short_time_limit_is_not_awaited(tmp_path, live, submit, await_ready):
    pending, payload = _existing(
        _cfg(tmp_path, time_limit="1-00:00:00"), "judge-a", phase="PENDING", ready=False
    )
    live.return_value = [(pending, payload)]

    result = DomynLLMSwarm.ensure(_cfg(tmp_path), min_ttl=timedelta(days=2))

    assert result.reused is False
    pending._await_ready.assert_not_called()
    submit.assert_called_once_with()


def test_waits_on_pending_match_with_latest_lower_bound(tmp_path, live, submit, await_ready):
    shorter = _existing(
        _cfg(tmp_path, time_limit="2-00:00:00"), "judge-a", phase="PENDING", ready=False
    )
    longer = _existing(
        _cfg(tmp_path, time_limit="3-00:00:00"), "judge-b", phase="PENDING", ready=False
    )
    for order in ([shorter, longer], [longer, shorter]):
        live.return_value = order

        result = DomynLLMSwarm.ensure(_cfg(tmp_path))

        assert result.swarm is longer[0]
    shorter[0]._await_ready.assert_not_called()


def test_waiter_redeploys_after_owner_failure(tmp_path, live, submit, await_ready):
    cfg = _cfg(tmp_path)
    pending, payload = _existing(cfg, "judge-a", phase="PENDING", ready=False)
    pending._await_ready.side_effect = RuntimeError("owner failed")
    live.side_effect = [[(pending, payload)], []]

    result = DomynLLMSwarm.ensure(cfg)

    assert result.reused is False
    assert live.call_count == 2
    submit.assert_called_once_with()
    await_ready.assert_called_once_with()


def test_waiter_reraises_when_second_wait_fails(tmp_path, live, submit, await_ready):
    cfg = _cfg(tmp_path)
    pending, payload = _existing(cfg, "judge-a", phase="PENDING", ready=False)
    pending._await_ready.side_effect = RuntimeError("owner failed")
    live.return_value = [(pending, payload)]

    with pytest.raises(RuntimeError, match="owner failed"):
        DomynLLMSwarm.ensure(cfg)

    assert live.call_count == 2
    assert pending._await_ready.call_count == 2
    submit.assert_not_called()


def test_new_deployment_failure_is_not_retried(tmp_path, live, submit, await_ready):
    await_ready.side_effect = RuntimeError("startup failed")

    with pytest.raises(RuntimeError, match="startup failed"):
        DomynLLMSwarm.ensure(_cfg(tmp_path))

    assert live.call_count == 1
    submit.assert_called_once_with()
    await_ready.assert_called_once_with()


def test_min_ttl_longer_than_time_limit_raises_min_ttl_too_long(tmp_path, live, submit):
    with pytest.raises(MinTtlTooLongError) as e:
        DomynLLMSwarm.ensure(_cfg(tmp_path, time_limit="1-00:00:00"), min_ttl=timedelta(hours=72))

    assert "3 days" in str(e.value)
    assert "1 day" in str(e.value)
    live.assert_not_called()
    submit.assert_not_called()


def test_min_ttl_longer_than_lb_wall_time_raises_min_ttl_too_long(tmp_path, live, submit):
    cfg = _cfg(tmp_path, time_limit="4-00:00:00", wall_time="24:00:00")

    with pytest.raises(MinTtlTooLongError) as e:
        DomynLLMSwarm.ensure(cfg, min_ttl=timedelta(hours=72))

    assert "4-00:00:00" in str(e.value)
    assert "24:00:00" in str(e.value)
    live.assert_not_called()
    submit.assert_not_called()


def test_colocated_lb_ignores_wall_time_for_min_ttl(tmp_path, live, submit, await_ready):
    cfg = _cfg(tmp_path, time_limit="4-00:00:00", wall_time="24:00:00", colocate=True)

    result = DomynLLMSwarm.ensure(cfg, min_ttl=timedelta(hours=72))

    assert result.reused is False
    submit.assert_called_once_with()


def test_pending_match_with_short_lb_wall_time_is_not_awaited(tmp_path, live, submit, await_ready):
    pending, payload = _existing(
        _cfg(tmp_path, wall_time="24:00:00"), "judge-a", phase="PENDING", ready=False
    )
    live.return_value = [(pending, payload)]

    result = DomynLLMSwarm.ensure(_cfg(tmp_path), min_ttl=timedelta(days=2))

    assert result.reused is False
    pending._await_ready.assert_not_called()
    submit.assert_called_once_with()


def test_expired_pending_mismatch_is_ignored(tmp_path, live, submit, await_ready):
    dead, payload = _existing(
        _cfg(tmp_path, model="a"),
        "judge-a",
        phase="PENDING",
        ready=False,
        expires_in=timedelta(hours=-1),
    )
    live.return_value = [(dead, payload)]

    result = DomynLLMSwarm.ensure(_cfg(tmp_path, model="b"))

    assert result.reused is False
    submit.assert_called_once_with()


def test_expired_pending_match_is_not_awaited(tmp_path, live, submit, await_ready):
    cfg = _cfg(tmp_path)
    dead, payload = _existing(
        cfg, "judge-a", phase="PENDING", ready=False, expires_in=timedelta(hours=-1)
    )
    live.return_value = [(dead, payload)]

    result = DomynLLMSwarm.ensure(cfg)

    assert result.reused is False
    dead._await_ready.assert_not_called()
    submit.assert_called_once_with()


def test_lock_is_released_when_submit_fails(tmp_path, live, submit, await_ready):
    cfg = _cfg(tmp_path)
    submit.side_effect = RuntimeError("sbatch failed")

    with pytest.raises(RuntimeError, match="sbatch failed"):
        DomynLLMSwarm.ensure(cfg)

    with deployment_lock(cfg.name, timeout_s=0):
        pass


@pytest.mark.skipif(importlib.util.find_spec("leptonai") is None, reason="leptonai not installed")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.filterwarnings("ignore:starlette.middleware.wsgi is deprecated")
def test_lepton_skips_min_ttl_check(tmp_path, live, submit, await_ready):
    cfg = DomynLLMSwarmConfig(
        name="judge",
        home_directory=tmp_path,
        image="image",
        model="m",
        replicas=1,
        gpus_per_replica=1,
        backend=LeptonConfig(type="lepton", workspace_id="ws-123"),
    )

    result = DomynLLMSwarm.ensure(cfg, min_ttl=timedelta(days=365))

    assert result.reused is False
    submit.assert_called_once_with()


def test_lock_is_released_before_waiting(tmp_path, live, submit, await_ready, monkeypatch):
    cfg = _cfg(tmp_path)
    pending, payload = _existing(cfg, "judge-a", phase="PENDING", ready=False)
    live.return_value = [(pending, payload)]
    held = threading.Event()

    def check_lock_free(**_):
        with deployment_lock(cfg.name, timeout_s=0):
            held.set()

    pending._await_ready.side_effect = check_lock_free

    DomynLLMSwarm.ensure(cfg)

    assert held.is_set()


def test_concurrent_ensure_deploys_once(tmp_path, live, await_ready, monkeypatch):
    monkeypatch.setattr(resolve, "deployment_lock", functools.partial(deployment_lock, poll_s=0.01))
    cfg = _cfg(tmp_path)
    submitted: list[DomynLLMSwarm] = []

    def slow_submit(self):
        time.sleep(0.2)
        submitted.append(self)
        live.return_value = [(self, _existing(cfg, self.name, phase="PENDING", ready=False)[1])]

    monkeypatch.setattr(DomynLLMSwarm, "_submit", slow_submit)
    results: list = []
    threads = [
        threading.Thread(target=lambda: results.append(DomynLLMSwarm.ensure(cfg))) for _ in range(2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(submitted) == 1
    assert len(results) == 2
    assert {r.swarm.name for r in results} == {submitted[0].name}
    assert sorted(r.reused for r in results) == [False, True]
