# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

import logging
from pathlib import Path
from unittest.mock import ANY, MagicMock, patch

import jinja2
import pytest

from domyn_swarm.backends.slurm import driver as slurm_driver_mod
from domyn_swarm.backends.slurm.driver import SlurmDriver
from domyn_swarm.config.router import VllmRouter
from domyn_swarm.config.slurm import (
    SlurmConfig,
    SlurmEndpointConfig,
)
from domyn_swarm.config.swarm import DomynLLMSwarmConfig
import domyn_swarm.runtime.collector as collector_mod
import domyn_swarm.runtime.lb_supervisor as supervisor_mod
import domyn_swarm.runtime.watchdog as watchdog_mod

PACKAGE_DIR = Path(slurm_driver_mod.__file__).resolve().parents[2]


@pytest.fixture
def dummy_config(tmp_path):
    return DomynLLMSwarmConfig(
        name="gpt4",
        image="/path/to/vllm.sif",
        model="gpt-4",
        replicas=2,
        template_path=tmp_path / "template.sh.j2",
        log_directory=tmp_path / "logs",
        home_directory=tmp_path,
        backend=SlurmConfig(
            type="slurm",
            partition="debug",
            account="test_account",
            qos="test_qos",
            endpoint=SlurmEndpointConfig(
                nginx_image="/path/to/nginx.sif",
            ),
        ).model_dump(),
    )


@pytest.fixture
def slurm_driver(dummy_config):
    return SlurmDriver(cfg=dummy_config)


@patch("domyn_swarm.backends.slurm.driver.subprocess.check_output")
@patch("domyn_swarm.backends.slurm.driver.jinja2.Environment.get_template")
def test_submit_replicas(mock_get_template, mock_check_output, slurm_driver, tmp_path):
    mock_template = MagicMock()
    mock_template.render.return_value = "#!/bin/bash\necho test"
    mock_get_template.return_value = mock_template
    mock_check_output.return_value = "12345;dummy"

    job_id = slurm_driver.submit_replicas("test_job", 4, 2, 4, 2, 2, str(tmp_path))
    assert job_id == 12345
    mock_get_template.assert_called()
    mock_check_output.assert_called()


@patch("domyn_swarm.backends.slurm.driver.subprocess.check_output")
@patch("domyn_swarm.backends.slurm.driver.jinja2.Environment.get_template")
def test_submit_endpoint(mock_get_template, mock_check_output, slurm_driver, tmp_path):
    mock_template = MagicMock()
    mock_template.render.return_value = "#!/bin/bash\necho lb"
    mock_get_template.return_value = mock_template
    mock_check_output.return_value = "67890"

    job_id = slurm_driver.submit_endpoint("test_lb_job", 12345, 4, tmp_path)
    assert job_id == 67890
    mock_get_template.assert_called()
    mock_check_output.assert_called_with(
        [
            "sbatch",
            "--parsable",
            "--dependency",
            "after:12345",
            "--export",
            "ALL,DEP_JOBID=12345",
            ANY,
        ],
        text=True,
    )


@pytest.mark.parametrize(
    ("endpoint_qos", "expected_qos"),
    [(None, "test_qos"), ("endpoint_qos", "endpoint_qos")],
)
def test_lb_template_uses_endpoint_qos_override(dummy_config, endpoint_qos, expected_qos):
    dummy_config.backend.endpoint.qos = endpoint_qos
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(dummy_config.backend.template_path.parent),
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
    )

    rendered = env.get_template("lb.sh.j2").render(
        cfg=dummy_config,
        job_name="test_lb_job",
        dep_jobid=12345,
        replicas=4,
        swarm_directory="/tmp/swarm",
        collector_script_path="/tmp/collector.py",
    )

    assert f"#SBATCH --qos={expected_qos}" in rendered


def _render_lb(cfg):
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(cfg.backend.template_path.parent),
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return env.get_template("lb.sh.j2").render(
        cfg=cfg,
        job_name="test_lb_job",
        dep_jobid=12345,
        replicas=4,
        swarm_directory="/tmp/swarm",
        collector_script_path="/tmp/collector.py",
        supervisor_script_path="/tmp/supervisor.py",
    )


def test_lb_template_defaults_collector_port_to_9100(dummy_config):
    assert 'COLLECTOR_PORT="${COLLECTOR_PORT:-9100}"' in _render_lb(dummy_config)


def test_lb_template_uses_configured_collector_port(dummy_config):
    dummy_config.backend.endpoint.collector_port = 9200
    assert 'COLLECTOR_PORT="${COLLECTOR_PORT:-9200}"' in _render_lb(dummy_config)


@patch("domyn_swarm.backends.slurm.driver.subprocess.check_output")
def test_get_node_from_jobid(mock_check_output, slurm_driver):
    mock_check_output.side_effect = ["nodespec\n", "node001\nnode002\n"]
    node = slurm_driver.get_node_from_jobid(11111)
    assert node == "node001"


@patch("domyn_swarm.backends.slurm.driver.subprocess.check_output")
def test_submit_endpoint_writes_static_server_conf(mock_check_output, slurm_driver, tmp_path):
    mock_check_output.return_value = "55555"
    swarm_dir = tmp_path / "swarms" / "s1"
    (swarm_dir / "serving").mkdir(parents=True)
    slurm_driver.submit_endpoint("job", 12345, 2, str(swarm_dir))
    server_conf = swarm_dir / "serving" / "10-server.conf"
    assert server_conf.exists()
    assert "proxy_pass http://llm;" in server_conf.read_text()


def _rendering_config(tmp_path, router: dict | None = None) -> DomynLLMSwarmConfig:
    """A config that renders the packaged templates, with every runtime file mounted."""
    return DomynLLMSwarmConfig.model_validate(
        {
            "name": "s",
            "model": "/models/m",
            "image": "/images/vllm.sif",
            "replicas": 4,
            "gpus_per_replica": 1,
            "gpus_per_node": 4,
            "home_directory": str(tmp_path),
            "backend": {
                "type": "slurm",
                "account": "a",
                "partition": "p",
                "qos": "q",
                "endpoint": {
                    "nginx_image": "/images/nginx.sif",
                    "router": router or {"type": "nginx"},
                    # the DCGM exporter is the only job that mounts core-counters.csv
                    "monitoring": {
                        "enabled": True,
                        "prometheus_image": "/images/prometheus.sif",
                        "nginx_exporter_image": "/images/nginx-exporter.sif",
                        "gpu_exporter": {"enabled": True, "kind": "dcgm"},
                    },
                },
            },
        }
    )


def test_jobs_mount_every_runtime_file_from_the_swarm_directory(tmp_path):
    cfg = _rendering_config(tmp_path)
    swarm_dir = tmp_path / "swarm"
    driver = SlurmDriver(cfg)
    scripts: list[str] = []

    def fake_sbatch(cmd, **_):
        scripts.append(Path(cmd[-1]).read_text())
        return "123"

    # fakes only check_output, i.e. the sbatch call: nothing is submitted, the rest runs for real
    with patch(
        "domyn_swarm.backends.slurm.driver.subprocess.check_output", side_effect=fake_sbatch
    ):
        driver.submit_replicas(
            "s",
            replicas=4,
            nodes=1,
            gpus_per_node=4,
            gpus_per_replica=1,
            replicas_per_node=4,
            swarm_directory=str(swarm_dir),
        )
    driver.stage_colocated_endpoint("s", cfg.replicas, str(swarm_dir))
    script = scripts[0] + (swarm_dir / "serving" / "lb.sh").read_text()

    mounts_dir = (swarm_dir / "mounts").resolve()
    for source, target in [
        (Path(watchdog_mod.__file__), "/opt/watchdog.py"),
        (Path(collector_mod.__file__), "/opt/watchdog_collector.py"),
        (Path(supervisor_mod.__file__), "/opt/lb_supervisor.py"),
        (PACKAGE_DIR / "data" / "dcgm" / "core-counters.csv", "/etc/dcgm-exporter/core.csv"),
    ]:
        copy = mounts_dir / source.name
        assert f"{copy.as_posix()}:{target}" in script
        assert copy.read_bytes() == source.read_bytes()
    assert PACKAGE_DIR.as_posix() not in script


def test_dynamo_frontend_loads_the_thunderagent_policy_from_the_swarm_directory(tmp_path):
    cfg = _rendering_config(tmp_path, router={"type": "dynamo", "policy": "thunderagent"})
    swarm_dir = tmp_path / "swarm"
    SlurmDriver(cfg).stage_colocated_endpoint("s", cfg.replicas, str(swarm_dir))
    script = (swarm_dir / "serving" / "lb.sh").read_text()

    copy = (swarm_dir / "mounts" / "dynamo_thunderagent.yaml").resolve()
    shipped = PACKAGE_DIR / "templates" / "routers" / "dynamo_thunderagent.yaml"
    assert copy.read_bytes() == shipped.read_bytes()
    assert f'--bind "$HOST_DIR",{copy.as_posix()} ' in script
    assert f"--router-policy-config {copy.as_posix()} " in script
    assert PACKAGE_DIR.as_posix() not in script


@patch("domyn_swarm.backends.slurm.driver.subprocess.check_output")
@patch("domyn_swarm.backends.slurm.driver.jinja2.Environment.get_template")
def test_consistent_hash_logs_warning(
    mock_get_template, mock_check_output, dummy_config, tmp_path, caplog, monkeypatch
):
    monkeypatch.setattr(slurm_driver_mod.logger, "propagate", True)
    mock_get_template.return_value.render.return_value = "#!/bin/bash\necho lb"
    mock_check_output.return_value = "67890"
    dummy_config.backend.endpoint.router = VllmRouter(
        binary="vllm-router", policy="consistent_hash"
    )

    with caplog.at_level(logging.WARNING):
        SlurmDriver(cfg=dummy_config).submit_endpoint("job", 12345, 2, str(tmp_path))

    assert (
        "vllm-router consistent_hash sends every request without a session ID to one replica"
        in caplog.text
    )
