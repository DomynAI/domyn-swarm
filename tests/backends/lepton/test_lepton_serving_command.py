# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import subprocess

import pytest

from domyn_swarm.backends.lepton.plan import _LLAMA_SERVER_LAUNCHER, _serving_command
from domyn_swarm.config.lepton import LeptonConfig
from domyn_swarm.config.swarm import DomynLLMSwarmConfig
from domyn_swarm.deploy.plans import build_plan


def _cfg(**fields):
    defaults = {
        "backend": LeptonConfig(type="lepton", workspace_id="ws"),
        "replicas": 1,
        "image": "img",
        "model": "org/model",
        "port": 8000,
        "gpus_per_replica": 2,
        "args": "",
    }
    return DomynLLMSwarmConfig.model_construct(**(defaults | fields))


def test_vllm_command_is_unchanged():
    cfg = _cfg(args="--max-model-len 8192")
    assert _serving_command(cfg) == [
        "vllm",
        "serve",
        "org/model",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--tensor-parallel-size",
        "2",
        "--max-model-len",
        "8192",
    ]


def test_llama_cpp_command_launches_llama_server():
    cfg = _cfg(engine="llama_cpp", model="/models/m.gguf", args="-c 8192 -np 4")
    assert _serving_command(cfg) == [
        "sh",
        "-c",
        _LLAMA_SERVER_LAUNCHER,
        "llama-server",
        "-m",
        "/models/m.gguf",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "-c",
        "8192",
        "-np",
        "4",
    ]


@pytest.mark.skipif(
    importlib.util.find_spec("leptonai") is None, reason="leptonai does not support Python 3.14"
)
def test_build_plan_uses_the_engine_command():
    cfg = _cfg(engine="llama_cpp", model="/models/m.gguf")
    container = build_plan(cfg).serving_spec["container"]
    assert container["command"][:4] == ["sh", "-c", _LLAMA_SERVER_LAUNCHER, "llama-server"]


def _fake_server(path):
    path.write_text('#!/bin/sh\nprintf "%s\\n" "$0" "$@"\n')
    path.chmod(0o755)


def _launch(script, path_dir):
    return subprocess.run(
        ["sh", "-c", script, "llama-server", "-m", "a b.gguf"],
        env={"PATH": f"{path_dir}:/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()


def test_launcher_runs_llama_server_from_path(tmp_path):
    _fake_server(tmp_path / "llama-server")
    assert _launch(_LLAMA_SERVER_LAUNCHER, tmp_path) == [
        str(tmp_path / "llama-server"),
        "-m",
        "a b.gguf",
    ]


def test_launcher_falls_back_to_the_app_directory(tmp_path):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    _fake_server(app_dir / "llama-server")
    script = _LLAMA_SERVER_LAUNCHER.replace("/app/", f"{app_dir}/")
    assert _launch(script, tmp_path / "empty") == [
        str(app_dir / "llama-server"),
        "-m",
        "a b.gguf",
    ]
