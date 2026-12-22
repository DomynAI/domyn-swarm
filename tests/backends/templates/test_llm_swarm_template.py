# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import jinja2
import pytest

from domyn_swarm.config.router import NginxRouter
from domyn_swarm.config.slurm import GpuExporterConfig

TPL_DIR = Path("src/domyn_swarm/templates")


def _cfg(
    gpu_enabled,
    kind="nvidia_smi",
    requeue=True,
    mem_per_cpu=None,
    request_memory=True,
    serve_template="serve/vllm.sh.j2",
    model="m",
    args="",
    monitoring=True,
):
    """Build a minimal config-like object exposing the real GpuExporterConfig methods."""
    gx = GpuExporterConfig(enabled=gpu_enabled, kind=kind)
    mon = SimpleNamespace(enabled=monitoring, mode="binary", gpu_exporter=gx)
    ep = SimpleNamespace(port=9000, monitoring=mon, ray_port=6379, router=NginxRouter())
    backend = SimpleNamespace(
        endpoint=ep,
        requires_ray=False,
        account="a",
        qos="q",
        partition="p",
        time_limit="1:00:00",
        requeue=requeue,
        request_memory=request_memory,
        preamble=[],
        modules=[],
        exclude_nodes=None,
        node_list=None,
        mail_user=None,
        container_gpu_args=lambda contained=False: "--nv",
    )
    return SimpleNamespace(
        backend=backend,
        gpus_per_node=4,
        gpus_per_replica=1,
        replicas=4,
        replicas_per_node=4,
        cpus_per_task=8,
        image="vllm.sif",
        model=model,
        serve_template=serve_template,
        args=args,
        port=9000,
        env={"HF_HOME": "/hf"},
        mail_user=None,
        mem_per_cpu=mem_per_cpu,
    )


def _render(cfg):
    """Render llm_swarm.sh.j2 with the same callables the driver passes."""
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(TPL_DIR),
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return env.get_template("llm_swarm.sh.j2").render(
        cfg=cfg,
        job_name="jx",
        swarm_directory="/swarm",
        path_exists=lambda *_: True,
        is_folder=lambda *_: True,
        cuda_visible_devices=["0", "1", "2", "3"],
        watchdog_script_path="/w.py",
        dswarm_agent_version="0.0.0",
        build_watchdog_args=lambda *a, **k: [],
        args_to_str=lambda *_: "",
    )


def test_gpu_exporter_launch_present_when_enabled():
    out = _render(_cfg(True))
    assert "nvidia_gpu_exporter" in out
    assert "gpu-$(hostname).target" in out
    assert "gpu-owner-" in out


def test_gpu_exporter_absent_when_disabled():
    out = _render(_cfg(False))
    assert "nvidia_gpu_exporter" not in out
    assert "gpu-owner-" not in out


def test_watchdog_wraps_vllm_when_enabled():
    """The watchdog supervises `vllm serve` as its child process."""
    cfg = _cfg(False)
    cfg.watchdog = SimpleNamespace(enabled=True)

    out = _render(cfg)

    assert "python3 /opt/watchdog.py" in out
    assert "vllm serve" in out


def test_watchdog_is_not_launched_when_disabled():
    """`watchdog.enabled: false` is documented as the master switch."""
    cfg = _cfg(False)
    cfg.watchdog = SimpleNamespace(enabled=False)

    out = _render(cfg)

    # The script stays bind-mounted (harmless); what matters is that it is not invoked.
    assert "python3 /opt/watchdog.py" not in out
    assert "vllm serve" in out, "the server itself must still start"


def test_requeue_directive_present_when_enabled():
    assert "#SBATCH --requeue" in _render(_cfg(False, requeue=True))


def test_requeue_directive_absent_when_disabled():
    """Sites that forbid requeueing must not get the directive at all."""
    assert "#SBATCH --requeue" not in _render(_cfg(False, requeue=False))


def test_whole_node_memory_by_default():
    out = _render(_cfg(False))
    assert "#SBATCH --mem=0" in out
    assert "--mem-per-cpu" not in out


def test_mem_per_cpu_replaces_whole_node_memory():
    """Steps inherit the per-CPU amount, so several replicas fit in one job."""
    out = _render(_cfg(False, mem_per_cpu="8G"))
    assert "#SBATCH --mem-per-cpu=8G" in out
    assert "#SBATCH --mem=0" not in out


def test_no_memory_directive_when_request_memory_is_off():
    """MN5 rejects any job that names a memory amount, even `--mem=0`."""
    out = _render(_cfg(False, request_memory=False))
    assert "#SBATCH --mem" not in out


def _llama_cpp_cfg(**overrides):
    fields = {"serve_template": "serve/llama_cpp.sh.j2", "model": "/models/m.gguf", **overrides}
    return _cfg(False, **fields)


def test_llama_cpp_launches_llama_server_without_tensor_parallelism():
    out = _render(_llama_cpp_cfg(args="-c 8192 -np 4"))

    assert "llama-server -m /models/m.gguf --host 0.0.0.0" in out
    assert "-c 8192 -np 4" in out
    assert "--port $port" in out
    assert "vllm serve" not in out
    assert "--tensor-parallel-size" not in out


def test_watchdog_wraps_llama_server_when_enabled():
    cfg = _llama_cpp_cfg()
    cfg.watchdog = SimpleNamespace(enabled=True)

    out = _render(cfg)

    assert out.index("python3 /opt/watchdog.py") < out.index("llama-server -m")


def test_llama_cpp_api_key_is_passed_through_the_environment():
    out = _render(_llama_cpp_cfg())

    key_check = out.index("if [[ -n $VLLM_API_KEY ]]; then")
    export = out.index('export "${DSWARM_CONTAINER_RUNTIME^^}ENV_LLAMA_ARG_API_KEY=$VLLM_API_KEY"')
    assert key_check < export < out.index("llama-server -m")
    assert "--api-key" not in out


@pytest.mark.parametrize(
    ("monitoring", "args", "count"),
    [(True, "", 1), (False, "", 0), (True, "--metrics", 1)],
)
def test_llama_cpp_metrics_flag_follows_monitoring(monitoring, args, count):
    out = _render(_llama_cpp_cfg(monitoring=monitoring, args=args))
    assert out.count("--metrics") == count
