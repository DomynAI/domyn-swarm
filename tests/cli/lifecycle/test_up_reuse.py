# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""``domyn-swarm up --reuse`` maps `DomynLLMSwarm.ensure` results and errors to the CLI."""

from datetime import timedelta
import json
import sys

import pytest
from typer.testing import CliRunner

from domyn_swarm.backends.slurm.readiness import SwarmReplicaFailure
import domyn_swarm.cli.main as main
from domyn_swarm.core.resolve import EnsureResult
from domyn_swarm.core.state.lock import LockTimeoutError
from domyn_swarm.exceptions import (
    ConfigMismatchError,
    MinTtlTooLongError,
    PathProblem,
    SwarmConfigPathError,
)

runner = CliRunner()


class _Swarm:
    name = "judge-01abc"


class _Ensure:
    def __init__(self, result=None, error: BaseException | None = None):
        self.result = result or EnsureResult(swarm=_Swarm(), reused=True)
        self.error = error
        self.calls: list[tuple[object, dict]] = []

    def __call__(self, cfg, **kwargs):
        self.calls.append((cfg, kwargs))
        if self.error is not None:
            raise self.error
        return self.result


@pytest.fixture
def ensure(monkeypatch, disable_autoupgrade):
    fake = _Ensure()
    monkeypatch.setattr(main, "_load_swarm_config", lambda *a, **k: object())
    monkeypatch.setattr(main.DomynLLMSwarm.__class__, "ensure", lambda self, *a, **k: fake(*a, **k))
    monkeypatch.setattr("domyn_swarm.core.status_report.collect_status_inputs", lambda s, n: None)
    monkeypatch.setattr(
        "domyn_swarm.core.status_report.build_status_payload",
        lambda name, s, inputs: {"schema_version": 1, "name": name},
    )
    return fake


def _up(*args, input=None):
    return runner.invoke(main.app, ["up", "-c", "-", *args], input=input)


def test_json_output_carries_reused_from_the_result(ensure):
    result = _up("--reuse", "-o", "json")

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["name"] == "judge-01abc"
    assert payload["reused"] is True


def test_json_output_reports_a_fresh_deployment(ensure):
    ensure.result = EnsureResult(swarm=_Swarm(), reused=False)

    result = _up("--reuse", "-o", "json")

    assert json.loads(result.stdout)["reused"] is False


def test_text_mode_off_a_tty_prints_only_the_name(ensure):
    result = _up("--reuse")

    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == "judge-01abc"


def test_text_mode_on_a_tty_prints_no_name(ensure, monkeypatch):
    result_swarm = ensure.result.swarm

    def attach_tty(cfg, **kwargs):
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
        return EnsureResult(swarm=result_swarm, reused=True)

    monkeypatch.setattr(type(ensure), "__call__", lambda self, cfg, **kw: attach_tty(cfg, **kw))

    result = _up("--reuse")

    assert result.exit_code == 0, result.output
    assert "judge-01abc" not in result.stdout


def test_min_ttl_is_passed_as_a_timedelta(ensure):
    _up("--reuse", "--min-ttl", "72h")

    assert ensure.calls[0][1]["min_ttl"] == timedelta(hours=72)


def test_defaults_pass_no_min_ttl_and_run_preflight(ensure):
    _up("--reuse")

    kwargs = ensure.calls[0][1]
    assert kwargs["min_ttl"] is None
    assert kwargs["preflight"] is True


def test_skip_preflight_disables_preflight_in_ensure(ensure):
    _up("--reuse", "--skip-preflight")

    assert ensure.calls[0][1]["preflight"] is False


def test_min_ttl_without_reuse_is_a_usage_error(ensure):
    result = _up("--min-ttl", "72h")

    assert result.exit_code == 2
    assert not ensure.calls


def test_invalid_min_ttl_is_a_usage_error(ensure):
    result = _up("--reuse", "--min-ttl", "soon")

    assert result.exit_code == 2
    assert not ensure.calls


def test_the_cli_does_not_run_preflight_itself(ensure, monkeypatch):
    def fail(cfg):
        raise AssertionError("check_config_paths must not run in the CLI")

    monkeypatch.setattr("domyn_swarm.config.preflight.check_config_paths", fail)

    assert _up("--reuse").exit_code == 0


def test_up_without_reuse_does_not_call_ensure(ensure, monkeypatch):
    monkeypatch.setattr(main, "_launch_up", lambda *a, **k: None)

    result = _up()

    assert result.exit_code == 0
    assert not ensure.calls


def test_config_mismatch_exits_2_with_the_diff(ensure):
    ensure.error = ConfigMismatchError("judge-01old", ["model: a -> b", "image: x -> y"])

    result = _up("--reuse")

    assert result.exit_code == 2
    assert "judge-01old" in result.stderr
    assert "model: a -> b" in result.stderr
    assert "image: x -> y" in result.stderr
    assert "domyn-swarm down judge-01old" in result.stderr
    assert result.stdout == ""


def test_min_ttl_too_long_exits_2(ensure):
    error = MinTtlTooLongError(timedelta(days=5), timedelta(days=2), time_limit="2-00:00:00")
    ensure.error = error

    result = _up("--reuse", "--min-ttl", "5d")

    assert result.exit_code == 2
    assert str(error) in result.stderr


def test_config_path_problems_exit_2_with_the_report(ensure):
    ensure.error = SwarmConfigPathError(
        [PathProblem("image", "/missing.sif", "does not exist", None)]
    )

    result = _up("--reuse")

    assert result.exit_code == 2
    assert "/missing.sif" in result.stderr


def test_lock_timeout_exits_1(ensure):
    error = LockTimeoutError("judge", None)
    ensure.error = error

    result = _up("--reuse")

    assert result.exit_code == 1
    assert str(error) in result.stderr


def test_replica_failure_exits_1(ensure):
    ensure.error = SwarmReplicaFailure("replica 0 died")

    result = _up("--reuse")

    assert result.exit_code == 1


def test_interrupt_aborts_without_a_prompt_and_points_to_the_logged_name(ensure):
    ensure.error = KeyboardInterrupt()

    result = _up("--reuse", input="")

    assert result.exit_code == 1
    assert "Cancel the swarm allocation?" not in result.output
    assert "domyn-swarm down <name>" in result.stderr
    assert "--config" not in result.stderr


@pytest.fixture
def submitting(monkeypatch, tmp_path, disable_autoupgrade):
    from domyn_swarm.config.slurm import SlurmConfig, SlurmEndpointConfig
    from domyn_swarm.config.swarm import DomynLLMSwarmConfig
    from domyn_swarm.core.swarm import DomynLLMSwarm

    cfg = DomynLLMSwarmConfig(
        name="judge",
        hf_home=".",
        model="b",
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
            time_limit="4-00:00:00",
            endpoint=SlurmEndpointConfig(
                cpus_per_task=1,
                nginx_image="/path/to/vllm.sif",
                mem="1GB",
                threads_per_core=1,
                wall_time="5-00:00:00",
                enable_proxy_buffering=True,
                nginx_timeout="60s",
                colocate=False,
            ),
        ),
    )
    monkeypatch.setenv("DOMYN_SWARM_HOME", str(tmp_path))
    monkeypatch.setattr(main, "_load_swarm_config", lambda *a, **k: cfg)
    monkeypatch.setattr("domyn_swarm.core.resolve.live_payloads", lambda name: [])
    monkeypatch.setattr(DomynLLMSwarm, "_submit", lambda self: None)
    monkeypatch.setattr(DomynLLMSwarm, "_await_ready", lambda self, **kwargs: None)
    monkeypatch.setattr("domyn_swarm.core.status_report.collect_status_inputs", lambda s, n: None)
    monkeypatch.setattr(
        "domyn_swarm.core.status_report.build_status_payload",
        lambda name, s, inputs: {"schema_version": 1, "name": name},
    )


@pytest.fixture
def resolve_logger_for(monkeypatch):
    import logging

    from domyn_swarm.core import resolve
    from domyn_swarm.helpers.logger import setup_logger

    resolve_logger = logging.getLogger(resolve.__name__)
    original_handlers = list(resolve_logger.handlers)

    def configure(stdout_is_tty: bool) -> None:
        resolve_logger.handlers.clear()
        monkeypatch.setattr(sys.stdout, "isatty", lambda: stdout_is_tty, raising=False)
        setup_logger(resolve.__name__, level=logging.INFO)

    yield configure

    resolve_logger.handlers[:] = original_handlers


@pytest.mark.parametrize("stdout_is_tty", [False, True])
def test_the_submitted_deployment_name_is_printed_to_stderr_in_json_mode(
    resolve_logger_for, submitting, stdout_is_tty
):
    resolve_logger_for(stdout_is_tty)

    result = _up("--reuse", "-o", "json")

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["name"].startswith("judge-")
    assert "Submitted deployment judge-" in result.stderr
