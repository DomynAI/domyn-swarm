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


def _llama_cpp_cfg(*, router=None, **extra):
    endpoint = {"nginx_image": "nginx.sif"}
    if router:
        endpoint["router"] = router
    fields = {
        "engine": "llama_cpp",
        "model": "/models/m-q4_k_m.gguf",
        "gpus_per_replica": 1,
        "gpus_per_node": 4,
        "replicas": 8,
        "backend_extra": {"endpoint": endpoint},
        **extra,
    }
    return _cfg(**fields)


def test_engine_defaults_to_vllm():
    cfg = _cfg(gpus_per_replica=1, gpus_per_node=4, replicas=2)
    assert cfg.engine == "vllm"
    assert cfg.serve_template == "serve/vllm.sh.j2"


def test_dynamo_router_selects_dynamo_serve_template():
    cfg = _cfg(
        gpus_per_replica=1,
        gpus_per_node=4,
        replicas=2,
        backend_extra={"endpoint": {"nginx_image": "nginx.sif", "router": {"type": "dynamo"}}},
    )
    assert cfg.serve_template == "serve/dynamo.sh.j2"


def test_llama_cpp_replicas_spread_over_nodes_without_ray():
    cfg = _llama_cpp_cfg()
    assert cfg.serve_template == "serve/llama_cpp.sh.j2"
    assert cfg.replicas_per_node == 4
    assert cfg.nodes == 2
    assert cfg.backend.requires_ray is False
    assert cfg.backend.template_path.name == "llm_swarm.sh.j2"


def test_llama_cpp_accepts_upper_case_gguf_suffix():
    assert _llama_cpp_cfg(model="/models/M.GGUF").model == "/models/M.GGUF"


@pytest.mark.parametrize(
    "router",
    [
        {"type": "vllm-router", "binary": "vllm-router"},
        {"type": "ramjet", "binary": "ramjet"},
        {"type": "dynamo"},
    ],
)
def test_llama_cpp_rejects_routers_other_than_nginx(router):
    with pytest.raises(ValidationError, match="supports only the nginx router"):
        _llama_cpp_cfg(router=router)


def test_llama_cpp_rejects_replicas_spanning_nodes():
    with pytest.raises(ValidationError, match="each replica on one node"):
        _llama_cpp_cfg(gpus_per_replica=8, replicas=1)


def test_llama_cpp_rejects_non_gguf_model():
    with pytest.raises(ValidationError, match=r"serves a `\.gguf` file"):
        _llama_cpp_cfg(model="org/model")


def test_llama_cpp_rejects_revision():
    with pytest.raises(ValidationError, match="`revision` does not apply"):
        _llama_cpp_cfg(revision="main")


def _lepton_llama_cpp_cfg(monkeypatch, tmp_path, *, endpoint=None, **extra):
    """Validate a Lepton llama.cpp config whose defaults.yaml provides a vLLM image."""
    from domyn_swarm.config import defaults as defaults_mod

    defaults_file = tmp_path / "defaults.yaml"
    defaults_file.write_text("image: vllm/vllm-openai:latest\n")
    monkeypatch.setenv("DOMYN_SWARM_DEFAULTS", str(defaults_file))
    defaults_mod.reload_defaults_cache()
    backend = {"type": "lepton", "workspace_id": "ws"}
    if endpoint:
        backend["endpoint"] = endpoint
    try:
        return DomynLLMSwarmConfig.model_validate(
            {
                "name": "s",
                "engine": "llama_cpp",
                "model": "/models/m.gguf",
                "gpus_per_replica": 1,
                "backend": backend,
                **extra,
            }
        )
    finally:
        defaults_mod.reload_defaults_cache()


@pytest.mark.parametrize("endpoint", [None, {"image": "ghcr.io/ggml-org/llama.cpp:server-cuda"}])
def test_llama_cpp_on_lepton_rejects_an_image_it_did_not_set(monkeypatch, tmp_path, endpoint):
    """`image` from defaults.yaml overrides `endpoint.image`, so neither is a llama.cpp image."""
    with pytest.raises(ValidationError, match=r"needs `image` set to a llama\.cpp image"):
        _lepton_llama_cpp_cfg(monkeypatch, tmp_path, endpoint=endpoint)


def test_llama_cpp_on_lepton_accepts_an_explicit_image(monkeypatch, tmp_path):
    cfg = _lepton_llama_cpp_cfg(
        monkeypatch, tmp_path, image="ghcr.io/ggml-org/llama.cpp:server-cuda"
    )
    assert cfg.engine == "llama_cpp"
    assert cfg.image == "ghcr.io/ggml-org/llama.cpp:server-cuda"


def test_llama_cpp_on_lepton_skips_the_slurm_node_rule(monkeypatch, tmp_path):
    cfg = _lepton_llama_cpp_cfg(
        monkeypatch,
        tmp_path,
        image="ghcr.io/ggml-org/llama.cpp:server-cuda",
        gpus_per_replica=8,
    )
    assert cfg.gpus_per_replica == 8


def test_engine_round_trips_through_persist_and_read(tmp_path):
    path = tmp_path / "swarm.yaml"
    _llama_cpp_cfg().persist(path)
    assert DomynLLMSwarmConfig.read(str(path)).engine == "llama_cpp"
