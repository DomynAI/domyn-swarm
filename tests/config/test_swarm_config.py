# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from pydantic import ValidationError
import pytest

from domyn_swarm.config.swarm import DomynLLMSwarmConfig


def _cfg(*, gpus_per_replica, gpus_per_node, replicas, backend_extra=None, **extra):
    """Build a validated swarm config with a fresh backend dict each call.

    The validator mutates the backend dict (e.g. sets ``requires_ray``), so
    every case must use its own dict to avoid cross-test leakage.
    """
    backend = {
        "type": "slurm",
        "account": "a",
        "partition": "p",
        "qos": "q",
        # nginx_image is normally sourced from defaults.yaml; pass it explicitly
        # so the test does not depend on a defaults file being present.
        "endpoint": {"nginx_image": "nginx.sif"},
    }
    if backend_extra:
        backend.update(backend_extra)
    return DomynLLMSwarmConfig.model_validate(
        {
            "name": "s",
            "model": "m",
            "image": "v.sif",
            "replicas": replicas,
            "gpus_per_replica": gpus_per_replica,
            "gpus_per_node": gpus_per_node,
            "backend": backend,
            **extra,
        }
    )


def test_ray_config_selects_ray_template():
    cfg = _cfg(gpus_per_replica=8, gpus_per_node=4, replicas=1)
    assert cfg.backend.requires_ray is True
    assert cfg.backend.template_path.name == "llm_swarm_ray.sh.j2"


def test_eight_gpus_per_node_fit_eight_single_gpu_replicas():
    cfg = _cfg(gpus_per_replica=1, gpus_per_node=8, replicas=8)
    assert cfg.replicas_per_node == 8
    assert cfg.nodes == 1
    assert cfg.backend.requires_ray is False


def test_non_ray_config_keeps_default_template():
    cfg = _cfg(gpus_per_replica=1, gpus_per_node=4, replicas=2)
    assert cfg.backend.requires_ray is False
    assert cfg.backend.template_path.name == "llm_swarm.sh.j2"


def test_user_template_override_respected_for_ray():
    cfg = _cfg(
        gpus_per_replica=8,
        gpus_per_node=4,
        replicas=1,
        backend_extra={"template_path": "/custom/my.sh.j2"},
    )
    assert cfg.backend.requires_ray is True
    assert cfg.backend.template_path.name == "my.sh.j2"


def _ray_cfg(**mon):
    """Build a validated swarm config with a fresh backend dict, requiring Ray.

    Mirrors ``_cfg`` above: the validator mutates the backend dict, so each
    case gets its own fresh dict to avoid cross-test leakage.
    """
    from domyn_swarm.config.swarm import DomynLLMSwarmConfig

    return DomynLLMSwarmConfig.model_validate(
        {
            "name": "s",
            "model": "m",
            "image": "v.sif",
            "replicas": 1,
            "gpus_per_replica": 8,
            "gpus_per_node": 4,
            "backend": {
                "type": "slurm",
                "account": "a",
                "partition": "p",
                "qos": "q",
                "endpoint": {
                    # See the note in ``_cfg``: keep the test independent of
                    # any defaults.yaml on the machine running it.
                    "nginx_image": "nginx.sif",
                    "monitoring": {"enabled": True, "mode": "binary", **mon},
                },
            },
        }
    )


def test_ray_metrics_auto_on_when_monitoring_and_ray():
    cfg = _ray_cfg()
    assert cfg.backend.endpoint.monitoring.ray_metrics.enabled is True


def test_ray_metrics_explicit_false_respected():
    cfg = _ray_cfg(ray_metrics={"enabled": False})
    assert cfg.backend.endpoint.monitoring.ray_metrics.enabled is False


def test_ray_metrics_off_when_not_ray():
    from domyn_swarm.config.swarm import DomynLLMSwarmConfig

    cfg = DomynLLMSwarmConfig.model_validate(
        {
            "name": "s",
            "model": "m",
            "image": "v.sif",
            "replicas": 2,
            "gpus_per_replica": 1,
            "gpus_per_node": 4,
            "backend": {
                "type": "slurm",
                "account": "a",
                "partition": "p",
                "qos": "q",
                "endpoint": {
                    "nginx_image": "nginx.sif",
                    "monitoring": {"enabled": True, "mode": "binary"},
                },
            },
        }
    )
    assert cfg.backend.endpoint.monitoring.ray_metrics.enabled is False


def test_ray_metrics_off_when_monitoring_disabled_but_ray():
    """monitoring disabled but requires_ray -> ray_metrics.enabled resolves to False."""
    cfg = _ray_cfg(enabled=False)
    assert cfg.backend.endpoint.monitoring.ray_metrics.enabled is False


def test_ray_metrics_off_when_monitoring_block_absent_ray():
    """No monitoring block at all (ray deployment) -> ray_metrics.enabled resolves to False."""
    cfg = _cfg(gpus_per_replica=8, gpus_per_node=4, replicas=1)
    assert cfg.backend.requires_ray is True
    assert cfg.backend.endpoint.monitoring.ray_metrics.enabled is False


def test_ray_metrics_off_when_monitoring_block_absent_non_ray():
    """No monitoring block at all (non-ray deployment) -> ray_metrics.enabled resolves to False."""
    cfg = _cfg(gpus_per_replica=1, gpus_per_node=4, replicas=2)
    assert cfg.backend.requires_ray is False
    assert cfg.backend.endpoint.monitoring.ray_metrics.enabled is False


def test_ray_metrics_explicit_true_respected_on_non_ray():
    """Explicit ray_metrics.enabled=True on a non-ray deployment stays True."""
    cfg = DomynLLMSwarmConfig.model_validate(
        {
            "name": "s",
            "model": "m",
            "image": "v.sif",
            "replicas": 2,
            "gpus_per_replica": 1,
            "gpus_per_node": 4,
            "backend": {
                "type": "slurm",
                "account": "a",
                "partition": "p",
                "qos": "q",
                "endpoint": {
                    "nginx_image": "nginx.sif",
                    "monitoring": {
                        "enabled": True,
                        "mode": "binary",
                        "ray_metrics": {"enabled": True},
                    },
                },
            },
        }
    )
    assert cfg.backend.requires_ray is False
    assert cfg.backend.endpoint.monitoring.ray_metrics.enabled is True


def test_requeue_defaults_to_enabled():
    cfg = _cfg(gpus_per_replica=1, gpus_per_node=4, replicas=2)
    assert cfg.backend.requeue is True


def test_requeue_can_be_disabled():
    """Sites that forbid `--requeue` opt out in YAML."""
    cfg = _cfg(
        gpus_per_replica=1,
        gpus_per_node=4,
        replicas=2,
        backend_extra={"requeue": False},
    )
    assert cfg.backend.requeue is False


def test_request_memory_defaults_to_enabled():
    cfg = _cfg(gpus_per_replica=1, gpus_per_node=4, replicas=2)
    assert cfg.backend.request_memory is True


def test_mem_per_cpu_requires_request_memory():
    with pytest.raises(ValidationError, match="mem_per_cpu"):
        _cfg(
            gpus_per_replica=1,
            gpus_per_node=4,
            replicas=2,
            backend_extra={"request_memory": False},
            mem_per_cpu="8G",
        )
