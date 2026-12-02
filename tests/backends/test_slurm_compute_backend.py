# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import shlex
from types import SimpleNamespace

import pytest

import domyn_swarm.backends.slurm.compute as mod
from domyn_swarm.backends.slurm.compute import SlurmComputeBackend
import domyn_swarm.backends.slurm.compute_helpers as helpers
from domyn_swarm.backends.slurm.srun_builder import SrunCommandBuilder
from domyn_swarm.platform.protocols import JobProbe, JobStatus


class FakeBuilder:
    last = None

    def __init__(self, cfg, jobid, nodelist):
        self.cfg = cfg
        self.jobid = jobid
        self.nodelist = nodelist
        self.env = {}
        self.extra_args = []
        self._exe = None
        FakeBuilder.last = self

    def with_env(self, env):
        self.env.update(env)
        return self

    def with_extra_args(self, args):
        self.extra_args.extend(args)
        return self

    def build(self, exe):
        self._exe = list(exe)
        return [
            "srun",
            f"--jobid={self.jobid}",
            f"--nodelist={self.nodelist}",
            *self.extra_args,
            *self._exe,
        ]


@pytest.fixture(autouse=True)
def patch_builder(monkeypatch):
    monkeypatch.setattr(mod, "SrunCommandBuilder", FakeBuilder)
    monkeypatch.setattr(mod, "rprint", lambda *a, **k: None)
    yield


def _mk_cfg(venv_path=None):
    return SimpleNamespace(venv_path=venv_path)


def _mk_swarm_cfg():
    return SimpleNamespace(backend=_mk_cfg())


def test_create_step_id_fifo_uses_swarm_jobs_dir(tmp_path, monkeypatch):
    created = {}

    def fake_mkfifo(path, mode):
        created["path"] = Path(path)
        created["mode"] = mode
        Path(path).write_text("")

    monkeypatch.setattr(helpers.os, "mkfifo", fake_mkfifo)

    swarm_dir = tmp_path / "swarms" / "demo"
    extras = {"swarm_directory": str(swarm_dir)}
    step_name = "my-step"

    fifo = mod._create_step_id_fifo(extras, step_name)

    assert fifo == swarm_dir / "jobs" / f"{step_name}.fifo"
    assert created["path"] == fifo
    assert created["mode"] == 0o600
    assert fifo.exists()


def test_submit_detach_uses_popen_and_returns_running(monkeypatch, tmp_path: Path):
    popen_calls = {}
    wait_calls = {}

    class FakePopen:
        def __init__(self, cmd, stdin, stdout, stderr, text, start_new_session, close_fds):
            popen_calls["cmd"] = cmd
            popen_calls["stdin"] = stdin
            popen_calls["stdout"] = stdout
            popen_calls["stderr"] = stderr
            popen_calls["text"] = text
            popen_calls["start_new_session"] = start_new_session
            popen_calls["close_fds"] = close_fds
            self.pid = 5555
            self.stdout = None

    monkeypatch.setattr(mod.subprocess, "Popen", FakePopen)

    def fake_wait_for_step_id(**kwargs):
        wait_calls["kwargs"] = kwargs
        return "123.0"

    monkeypatch.setattr(helpers, "_wait_for_step_id", fake_wait_for_step_id)

    be = SlurmComputeBackend(cfg=_mk_cfg(), lb_jobid=123, lb_node="nodeA")

    handle = be.submit(
        name="my-job",
        image=None,
        command=["python", "-c", "print(1)"],
        env={"A": "B"},
        detach=True,
        extras={"swarm_directory": str(tmp_path / "swarm")},
    )

    b = FakeBuilder.last
    assert b is not None
    assert b.env == {"A": "B"}
    assert b._exe[0:2] == ["bash", "-lc"]
    assert 'echo "${SLURM_JOB_ID}.${SLURM_STEP_ID}"' in b._exe[2]

    assert popen_calls["cmd"][:4] == [
        "srun",
        "--jobid=123",
        "--nodelist=nodeA",
        b.extra_args[0],
    ]
    assert "--output=" in b.extra_args[1]
    assert "--error=" in b.extra_args[2]
    bash_idx = 3 + len(b.extra_args)
    assert popen_calls["cmd"][bash_idx] == "bash"
    assert popen_calls["cmd"][bash_idx + 1] == "-lc"
    assert 'echo "${SLURM_JOB_ID}.${SLURM_STEP_ID}"' in popen_calls["cmd"][bash_idx + 2]
    assert "exec python -c 'print(1)'" in popen_calls["cmd"][bash_idx + 2]
    assert popen_calls["start_new_session"] is True
    assert popen_calls["close_fds"] is True
    assert popen_calls["text"] is True

    assert handle.status is JobStatus.RUNNING
    assert handle.meta["pid"] == 5555
    assert handle.meta["external_id"] == "123.0"
    assert "log_paths" in handle.meta
    assert handle.meta["log_paths"]["stdout"].endswith(".out")
    assert handle.meta["log_paths"]["stderr"].endswith(".err")
    assert handle.id == "123.0"
    assert handle.meta["cmd"] == shlex.join(popen_calls["cmd"])  # joined string
    assert wait_calls["kwargs"]["job_id"] == 123
    assert wait_calls["kwargs"]["step_name"] == b.extra_args[0].split("=", 1)[1]


def test_submit_detach_fails_if_external_id_unresolved(monkeypatch):
    class FakePopen:
        def __init__(self, cmd, stdin, stdout, stderr, text, start_new_session, close_fds):
            self.pid = 5555
            self.stdout = None

    terminate_calls = []
    monkeypatch.setattr(mod.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(mod, "_resolve_external_id", lambda **kwargs: None)
    monkeypatch.setattr(
        mod, "_terminate_process_group", lambda pid, grace_s=3.0: terminate_calls.append(pid)
    )

    be = SlurmComputeBackend(cfg=_mk_cfg(), lb_jobid=123, lb_node="nodeA")

    with pytest.raises(RuntimeError, match="Failed to resolve detached Slurm step id"):
        be.submit(
            name="my-job",
            image=None,
            command=["python", "-c", "print(1)"],
            env={"A": "B"},
            detach=True,
        )

    assert terminate_calls == [5555]


def test_submit_sync_uses_run_and_returns_succeeded(monkeypatch):
    run_calls = {}

    def fake_run(cmd, check):
        run_calls["cmd"] = cmd
        run_calls["check"] = check
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)

    be = SlurmComputeBackend(cfg=_mk_cfg(), lb_jobid=42, lb_node="n1")

    handle = be.submit(
        name="job-1",
        image=None,
        command=["echo", "ok"],
        env=None,
        detach=False,
    )

    assert run_calls["cmd"] == ["srun", "--jobid=42", "--nodelist=n1", "echo", "ok"]
    assert run_calls["check"] is True

    assert handle.status is JobStatus.SUCCEEDED
    assert handle.id == "job-1"
    assert handle.meta["cmd"] == shlex.join(run_calls["cmd"])


def test_submit_adds_resource_flags(monkeypatch):
    run_calls = {}

    def fake_run(cmd, check):
        run_calls["cmd"] = cmd
        run_calls["check"] = check
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)

    be = SlurmComputeBackend(cfg=_mk_cfg(), lb_jobid=11, lb_node="n-res")
    handle = be.submit(
        name="job-res",
        image=None,
        command=["echo", "hi"],
        resources={"cpus_per_task": 8, "mem": "24G", "exclusive": True, "tmp": False},
        detach=False,
    )

    b = FakeBuilder.last
    assert b.extra_args == ["--cpus-per-task=8", "--mem=24G", "--exclusive"]

    assert run_calls["cmd"] == [
        "srun",
        "--jobid=11",
        "--nodelist=n-res",
        "--cpus-per-task=8",
        "--mem=24G",
        "--exclusive",
        "echo",
        "hi",
    ]
    assert handle.status is JobStatus.SUCCEEDED
    assert handle.id == "job-res"


def test_default_python_uses_venv_when_dir_exists(tmp_path: Path):
    venv_dir = tmp_path / "venv"
    venv_dir.mkdir()
    # It only checks is_dir(); we don't need to create bin/python file
    cfg = _mk_cfg(venv_path=venv_dir)

    be = SlurmComputeBackend(cfg=cfg, lb_jobid=1, lb_node="n")
    out = be.default_python(_mk_swarm_cfg())
    assert out == str(venv_dir / "bin" / "python")


def test_default_python_falls_back_to_mixin(monkeypatch):
    monkeypatch.setattr(
        mod.DefaultComputeMixin,
        "default_python",
        lambda self, cfg: "SENTINEL_PY",
        raising=False,
    )

    cfg = _mk_cfg(venv_path=None)
    be = SlurmComputeBackend(cfg=cfg, lb_jobid=1, lb_node="n")
    assert be.default_python(cfg) == "SENTINEL_PY"


def test_probe_with_external_id_uses_slurm_probe(monkeypatch):
    be = SlurmComputeBackend(cfg=_mk_cfg(), lb_jobid=1, lb_node="n")
    handle = SimpleNamespace(status=JobStatus.RUNNING, meta={"external_id": "123.0"})
    monkeypatch.setattr(
        mod,
        "_probe_slurm",
        lambda external_id: JobProbe(
            status=JobStatus.SUCCEEDED, raw_status="COMPLETED", source="slurm"
        ),
    )
    probe = be.probe(handle)
    assert probe.status is JobStatus.SUCCEEDED
    assert probe.raw_status == "COMPLETED"
    assert handle.status is JobStatus.SUCCEEDED


def test_wait_without_external_id_or_pid_returns_failed_for_non_terminal():
    be = SlurmComputeBackend(cfg=_mk_cfg(), lb_jobid=1, lb_node="n")
    handle = SimpleNamespace(status=JobStatus.PENDING, meta={})
    assert be.wait(handle) is JobStatus.FAILED


def test_wait_without_external_id_or_pid_keeps_terminal_status():
    be = SlurmComputeBackend(cfg=_mk_cfg(), lb_jobid=1, lb_node="n")
    handle = SimpleNamespace(status=JobStatus.SUCCEEDED, meta={})
    assert be.wait(handle) is JobStatus.SUCCEEDED


def test_wait_with_external_id_uses_slurm_poll(monkeypatch):
    be = SlurmComputeBackend(cfg=_mk_cfg(), lb_jobid=1, lb_node="n")
    handle = SimpleNamespace(status=JobStatus.RUNNING, meta={"external_id": "123.0"})
    monkeypatch.setattr(mod, "_wait_for_slurm", lambda *a, **k: JobStatus.SUCCEEDED)
    assert be.wait(handle) is JobStatus.SUCCEEDED


def test_wait_with_external_id_streams_log_files(monkeypatch):
    be = SlurmComputeBackend(cfg=_mk_cfg(), lb_jobid=1, lb_node="n")
    handle = SimpleNamespace(
        status=JobStatus.RUNNING,
        meta={
            "external_id": "123.0",
            "log_paths": {"stdout": "/tmp/job.out", "stderr": "/tmp/job.err"},
        },
    )
    calls = {}

    def _fake_wait_stream(*args, **kwargs):
        calls["kwargs"] = kwargs
        return JobStatus.SUCCEEDED

    monkeypatch.setattr(mod, "_wait_for_slurm_with_log_stream", _fake_wait_stream)
    assert be.wait(handle, stream_logs=True) is JobStatus.SUCCEEDED
    assert calls["kwargs"]["stdout_path"] == "/tmp/job.out"
    assert calls["kwargs"]["stderr_path"] == "/tmp/job.err"


def test_probe_without_external_id_returns_failed():
    be = SlurmComputeBackend(cfg=_mk_cfg(), lb_jobid=1, lb_node="n")
    handle = SimpleNamespace(status=JobStatus.RUNNING, meta={})
    probe = be.probe(handle)
    assert probe.status is JobStatus.FAILED
    assert probe.raw_status == "MISSING_EXTERNAL_ID"


def test_cancel_without_external_id_is_noop():
    be = SlurmComputeBackend(cfg=_mk_cfg(), lb_jobid=1, lb_node="n")
    handle = SimpleNamespace(status=JobStatus.RUNNING, meta={"pid": 777})
    be.cancel(handle)
    assert handle.status is JobStatus.RUNNING


def test_cancel_external_id_calls_scancel(monkeypatch):
    calls = []
    monkeypatch.setattr(mod, "_cancel_slurm", lambda ext: calls.append(ext))
    be = SlurmComputeBackend(cfg=_mk_cfg(), lb_jobid=1, lb_node="n")
    handle = SimpleNamespace(status=JobStatus.RUNNING, meta={"external_id": "123.0"})
    be.cancel(handle)
    assert calls == ["123.0"]
    assert handle.status is JobStatus.CANCELLED


def test_cancel_then_wait_returns_cancelled(monkeypatch):
    be = SlurmComputeBackend(cfg=_mk_cfg(), lb_jobid=1, lb_node="n")
    handle = SimpleNamespace(status=JobStatus.RUNNING, meta={"external_id": "123.0"})
    monkeypatch.setattr(mod, "_cancel_slurm", lambda ext: None)
    monkeypatch.setattr(mod, "_wait_for_slurm", lambda *a, **k: JobStatus.CANCELLED)
    be.cancel(handle)
    status = be.wait(handle, stream_logs=False)
    assert status is JobStatus.CANCELLED


def _mk_endpoint_cfg(*, require_allocated_node: bool):
    endpoint = SimpleNamespace(
        mem="16GB", cpus_per_task=32, require_allocated_node=require_allocated_node
    )
    return SimpleNamespace(venv_path=None, endpoint=endpoint)


def test_default_resources_uses_endpoint_values():
    cfg = _mk_endpoint_cfg(require_allocated_node=False)
    be = SlurmComputeBackend(cfg=cfg, lb_jobid=1, lb_node="n1")

    assert be.default_resources(cfg) == {"cpus_per_task": 32, "mem": "16GB"}


def test_default_resources_take_whole_allocation_when_required():
    cfg = _mk_endpoint_cfg(require_allocated_node=True)
    be = SlurmComputeBackend(cfg=cfg, lb_jobid=1, lb_node="n1")

    assert be.default_resources(cfg) == {"mem": "0"}


@pytest.mark.parametrize(
    ("resources", "expected_mem", "expected_cpus"),
    [
        ({"mem": "0"}, ["--mem=0"], []),
        ({"mem": "64G", "cpus_per_task": 8}, ["--mem=64G"], ["--cpus-per-task=8"]),
    ],
)
def test_submit_in_allocation_renders_only_requested_mem_and_cpus(
    monkeypatch, resources, expected_mem, expected_cpus
):
    monkeypatch.setattr(mod, "SrunCommandBuilder", SrunCommandBuilder)
    monkeypatch.setenv("SLURM_JOB_ID", "999")
    run_calls = {}
    monkeypatch.setattr(mod.subprocess, "run", lambda cmd, check: run_calls.setdefault("cmd", cmd))
    cfg = _mk_endpoint_cfg(require_allocated_node=True)
    be = SlurmComputeBackend(cfg=cfg, lb_jobid=11, lb_node="lb-node")

    be.submit(name="job", image=None, command=["true"], resources=resources)

    cmd = run_calls["cmd"]
    assert [a for a in cmd if a.startswith("--mem")] == expected_mem
    assert [a for a in cmd if a.startswith("--cpus-per-task")] == expected_cpus
    assert "--jobid=11" not in cmd
