# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from os.path import exists as path_exists
from pathlib import Path
import subprocess

import jinja2
import pytest

import domyn_swarm
from domyn_swarm.backends.slurm.driver import _is_folder as is_folder
from domyn_swarm.config.slurm import SlurmConfig, SlurmEndpointConfig
from domyn_swarm.config.swarm import DomynLLMSwarmConfig
from domyn_swarm.runtime import watchdog_args as watchdog_args_mod

AMD_GPU_ARGS = "--bind /dev/kfd,/dev/dri"
TEMPLATES = Path(domyn_swarm.__file__).parent / "templates"


def _slurm_config(**kwargs) -> SlurmConfig:
    return SlurmConfig(
        partition="p",
        account="a",
        qos="q",
        endpoint=SlurmEndpointConfig(nginx_image="/path/to/nginx.sif"),
        **kwargs,
    )


def _render(gpu_vendor: str | None, gpus_per_replica: int = 1) -> str:
    """Render the cluster script the way SlurmDriver does; more GPUs than a node selects Ray."""
    import domyn_swarm.runtime.watchdog as watchdog_mod

    backend = {} if gpu_vendor is None else {"gpu_vendor": gpu_vendor}
    cfg = DomynLLMSwarmConfig(
        name="gpu",
        image="/path/to/vllm.sif",
        model="m",
        gpus_per_node=4,
        gpus_per_replica=gpus_per_replica,
        backend={"type": "slurm"} | _slurm_config(**backend).model_dump(exclude_unset=True),
    )
    template_path = cfg.backend.template_path
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(template_path.parent),
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return env.get_template(template_path.name).render(
        cfg=cfg,
        job_name="gpu",
        path_exists=path_exists,
        is_folder=is_folder,
        cuda_visible_devices="0,1,2,3",
        swarm_directory="/tmp/swarm",
        watchdog_script_path=Path(watchdog_mod.__file__).resolve().as_posix(),
        build_watchdog_args=watchdog_args_mod.build_watchdog_args,
        args_to_str=watchdog_args_mod.args_to_str,
        dswarm_agent_version=domyn_swarm.__version__,
    )


def test_gpu_vendor_defaults_to_nvidia():
    assert _slurm_config().gpu_vendor == "nvidia"
    assert _slurm_config().container_gpu_args() == "--nv"
    assert _slurm_config().container_gpu_args(contained=True) == "--nv"


def test_amd_binds_device_files_only_into_contained_containers():
    # Binding /dev/kfd over the host's /dev makes the GPU unusable; --contain hides it.
    assert _slurm_config(gpu_vendor="amd").container_gpu_args() == ""
    assert _slurm_config(gpu_vendor="amd").container_gpu_args(contained=True) == AMD_GPU_ARGS


def test_gpu_vendor_rejects_other_values():
    with pytest.raises(ValueError):
        _slurm_config(gpu_vendor="intel")


@pytest.mark.parametrize("gpus_per_replica", [1, 8])
def test_nvidia_passes_nv_and_leaves_visible_devices_alone(gpus_per_replica):
    rendered = _render(None, gpus_per_replica)
    assert " --nv " in rendered
    assert "/dev/kfd" not in rendered
    assert "HIP_VISIBLE_DEVICES" not in rendered


def test_amd_single_node_shares_the_host_devices():
    rendered = _render("amd")
    assert " --nv " not in rendered
    assert "--rocm" not in rendered
    assert "/dev/kfd" not in rendered
    assert 'exec --bind $MOUNTS  --writable-tmpfs "$VLLM_IMAGE"' in rendered


def test_amd_ray_binds_device_files_and_sets_hip_devices_on_head_and_workers():
    rendered = _render("amd", gpus_per_replica=8)
    assert " --nv " not in rendered
    # The head instance, the worker instances and the vLLM server exec.
    assert rendered.count(AMD_GPU_ARGS) == 3
    assert rendered.count("export HIP_VISIBLE_DEVICES=") == 2


@pytest.mark.parametrize("gpu_vendor", [None, "amd"])
def test_ray_scripts_parse(gpu_vendor):
    rendered = _render(gpu_vendor, gpus_per_replica=8)
    # The workers' script is a single-quoted `bash -c` argument, which `bash -n` on the
    # whole script does not look into.
    start = rendered.index("bash -c '\n", rendered.index("function start_ray_workers()"))
    worker = rendered[start + len("bash -c '\n") : rendered.index("\n     ' 2>&1 &", start)]
    for script in (rendered, worker):
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)


def _hip_visible_devices(env: dict[str, str]) -> str:
    """Run the template's snippet and return the HIP_VISIBLE_DEVICES it leaves."""
    snippet = (
        jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
        .from_string((TEMPLATES / "_hip_visible_devices.sh.j2").read_text())
        .render()
    )
    result = subprocess.run(
        ["bash", "-c", snippet + '\nprintf "%s" "${HIP_VISIBLE_DEVICES-unset}"'],
        env={"PATH": "/usr/bin:/bin", **env},
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"ROCR_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"}, "0,1,2,3,4,5,6,7"),
        ({"ROCR_VISIBLE_DEVICES": "4,5"}, "0,1"),
        ({"ROCR_VISIBLE_DEVICES": "3"}, "0"),
        ({"ROCR_VISIBLE_DEVICES": "4,5", "HIP_VISIBLE_DEVICES": "1"}, "1"),
        ({}, "unset"),
    ],
)
def test_hip_visible_devices_numbers_the_rocr_devices_from_zero(env, expected):
    assert _hip_visible_devices(env) == expected


def test_hip_visible_devices_snippet_has_no_single_quotes():
    # Rendered inside the workers' single-quoted `bash -c` script.
    assert "'" not in (TEMPLATES / "_hip_visible_devices.sh.j2").read_text().split("#}", 1)[1]
