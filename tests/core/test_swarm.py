# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from domyn_swarm.config.plan import DeploymentPlan
from domyn_swarm.core.job_run import JobRunSpec
import domyn_swarm.core.swarm as mod
from domyn_swarm.core.swarm import DomynLLMSwarm
from domyn_swarm.deploy.deployment import Deployment
from domyn_swarm.platform.protocols import (
    JobDefaults,
    JobHandle,
    JobProbe,
    JobStatus,
    ServingHandle,
    ServingPhase,
)

# ---------------------------
# Tiny fakes used in tests
# ---------------------------


class FakeStateMgr:
    last_created = None
    last_updated = None
    saved = 0
    deleted = 0
    record = None

    @classmethod
    def save(cls, deployment_name, swarm_payload, cfg_payload, handle_payload):
        cls.saved += 1

    @classmethod
    def load_record(cls, deployment_name: str):
        cls.record = deployment_name
        return {"name": deployment_name}, {"cfg": 1}, {"handle": 1}

    @classmethod
    def delete_record(cls, name: str):
        cls.deleted += 1

    @classmethod
    def create_job(cls, **kwargs):
        cls.last_created = kwargs
        return "job-1"

    @classmethod
    def update_job(cls, job_id: str, **kwargs):
        cls.last_updated = {"job_id": job_id, **kwargs}


class FakeDeployment:
    def __init__(self, serving=None, compute=None, extras=None):
        self.serving = serving
        self.compute = compute
        self.extras = extras
        self.up_calls = []
        self.down_calls = []
        self.run_calls = []
        self.ensure_ready_calls = 0

    def up(self, name, ctx):
        spec = {k: str(v) for k, v in ctx.serving_spec.items()}  # make a copy
        self.up_calls.append((name, json.loads(json.dumps(spec)), ctx))
        return ServingHandle(id=name, url="http://host:9000", meta={"name": name})

    def run(
        self,
        *,
        name,
        image,
        command,
        env,
        resources,
        detach,
        nshards=None,
        shard_id=None,
        mail_user=None,
    ):
        self.run_calls.append(
            {
                "name": name,
                "image": image,
                "command": list(command),
                "env": dict(env),
                "resources": resources,
                "detach": detach,
            }
        )
        # Return a JobHandle-like object with .meta for pid
        return SimpleNamespace(id="job-1", status="PENDING", meta={"pid": 4321})

    def down(self, handle):
        self.down_calls.append(handle.id)

    def ensure_ready(self):
        self.ensure_ready_calls += 1

    def wait_ready(self, timeout_s, *, extras=None):
        self.ensure_ready_calls += 1
        return ServingHandle(id="ready", url="http://ready:9000", meta={"name": "ready"})


class FakeComputeBackend:
    def __init__(self, resources=None):
        self.resources = resources if resources is not None else {"shape": "gpu.1x"}

    def job_defaults(self, cfg):
        return JobDefaults(
            python="python", image="repo/image:tag", resources=self.resources, env={"A": "B"}
        )


def fake_plan(platform="lepton", compute_factory=None):
    return DeploymentPlan(
        name_hint=platform,
        platform=platform,
        serving=SimpleNamespace(),
        compute=FakeComputeBackend(),
        compute_factory=compute_factory,
        serving_spec={"replicas": 1, "resource_shape": "gpu.4xh200"},
        job_resources={},
        extras={},
    )


# ---------------------------
# Fixtures & helpers
# ---------------------------


@pytest.fixture(autouse=True)
def patch_state_mgr(monkeypatch):
    # Replace SwarmStateManager in the module with our fake
    monkeypatch.setattr(mod, "SwarmStateManager", FakeStateMgr)
    FakeStateMgr.saved = 0
    FakeStateMgr.deleted = 0
    FakeStateMgr.record = None
    monkeypatch.setattr(DomynLLMSwarm, "model_dump", lambda self, **kwargs: {})
    yield


@pytest.fixture(autouse=True)
def patch_deployment(monkeypatch):
    monkeypatch.setattr(mod, "Deployment", FakeDeployment)
    yield


@pytest.fixture(autouse=True)
def patch_to_path(monkeypatch):
    # Ensure to_path simply returns a Path
    monkeypatch.setattr(mod, "to_path", lambda p: Path(p))
    yield


@pytest.fixture
def cfg_stub(tmp_path):
    stub = SimpleNamespace(
        name="name",
        model="m1",
        wait_endpoint_s=30,
        backend=SimpleNamespace(env={"X": "Y"}, type="lepton"),
        home_directory=tmp_path,
    )
    stub.persist = lambda path: None
    stub.model_dump = lambda **kwargs: {}
    return stub


def make_swarm(cfg, plan=None):
    """
    Create a DomynLLMSwarm instance using model_construct to avoid
    pydantic validations and then manually inject plan/deployment/state.

    `_plan` and `_deployment` are lazy read-only properties, so the fakes go
    into the caches they memoize into. `platform` is a read-only property
    derived from `cfg.backend.type`, so it needs no manual injection here.
    """
    # pydantic v2: model_construct
    swarm = DomynLLMSwarm.model_construct(
        name="My_Swarm",
        cfg=cfg,
        endpoint=None,
        delete_on_exit=False,
        serving_handle=None,
    )
    # Inject state mgr and deployment based on plan, pre-empting the lazy build
    plan = plan if plan is not None else fake_plan()
    swarm._plan_cache = plan  # type: ignore[assignment]
    swarm._deployment_cache = FakeDeployment(
        serving=plan.serving, compute=plan.compute, extras=plan.extras
    )  # type: ignore[assignment]
    return swarm


# ---------------------------
# Tests
# ---------------------------


def test_enter_sets_endpoint_persists_and_sets_compute(cfg_stub):
    swarm = make_swarm(cfg_stub)
    with swarm as s:
        assert s.endpoint == "http://ready:9000"
        assert isinstance(s.serving_handle, ServingHandle)
        # Deployment was called with a sanitized name
        _, spec, ctx = swarm._deployment.up_calls[-1]  # type: ignore[attr-defined]
        assert ctx.timeout_s == cfg_stub.wait_endpoint_s
        assert spec["replicas"] == "1"
        assert spec["resource_shape"] == "gpu.4xh200"
        assert "swarm_directory" in spec
        # Compute backend set from plan for lepton
        assert s._deployment.compute is s._plan.compute  # type: ignore[attr-defined]
        # State persisted at least once
        assert FakeStateMgr.saved >= 1


def test_exit_with_delete_on_exit_calls_cleanup(cfg_stub):
    swarm = make_swarm(cfg_stub)
    swarm.delete_on_exit = True
    with swarm:
        pass
    # After exiting context, cleanup called → deployment.down invoked once
    assert swarm._deployment.down_calls == ["my_swarm" if False else swarm.serving_handle.id]  # type: ignore[attr-defined]


@pytest.mark.skip(reason="Validation not implemented yet")
def test_deployment_name_sanitization_lepton(cfg_stub):
    swarm = make_swarm(cfg_stub)
    swarm.cfg.backend.type = "lepton"
    swarm.name = "Bad*Name/With Spaces & VeryVeryVeryVeryVeryLong0123456789"
    out = swarm._deployment_name()
    assert all(ch.isalnum() or ch in "-_" for ch in out)
    assert len(out) <= 36
    assert out  # non-empty


@pytest.mark.skip(reason="Validation not implemented yet")
def test_deployment_name_sanitization_slurm(cfg_stub):
    swarm = make_swarm(cfg_stub)
    swarm.cfg.backend.type = "slurm"
    swarm.name = "Ok_Name-123$%^"
    out = swarm._deployment_name()
    assert all(ch.isalnum() or ch in "-_" for ch in out)
    assert len(out) <= 80


def test_submit_job_builds_command_env_and_calls_run(cfg_stub, monkeypatch):
    swarm = make_swarm(cfg_stub)
    with swarm:  # sets endpoint & serving_handle
        pass

    # Dummy job with to_kwargs
    class DummyJob:
        name = "job"
        checkpoint_interval = 15

        def to_kwargs(self):
            return {"alpha": 1}

    job = DummyJob()

    # Ensure deployment has a compute backend and ensure_ready hook
    dep = swarm._deployment  # type: ignore[attr-defined]
    dep.compute = FakeComputeBackend()  # replace to track calls

    handle = swarm.submit_job(
        job,
        run=JobRunSpec(
            input_path=Path("/tmp/in.parquet"),
            output_path=Path("/tmp/out.parquet"),
            num_shards=2,
            shard_output=True,
            detach=True,
            limit=5,
            checkpoint_dir=Path("/tmp/.ckpt"),
        ),
    )
    assert handle.pid == 4321

    # Ensure ensure_ready was invoked
    assert dep.ensure_ready_calls == 2

    # Inspect last run call
    call = dep.run_calls[-1]
    # command contains python, module, args and our limit
    cmd = call["command"]
    assert cmd[:3] == ["python", "-m", "domyn_swarm.jobs.cli.run"]
    assert f"--endpoint={swarm.endpoint}" in cmd
    assert "--job-kwargs" in cmd
    assert "--shard-output" in cmd
    # The item right after "--job-kwargs" must be the JSON we created
    idx = cmd.index("--job-kwargs")
    kwargs_json = cmd[idx + 1]
    assert json.loads(kwargs_json) == {"alpha": 1}
    # Limit included
    assert any(arg == "--limit=5" for arg in cmd)
    # env merged from cfg.backend (+ overrides from compute)
    env = call["env"]
    assert env["ENDPOINT"] == swarm.endpoint
    assert env["MODEL"] == cfg_stub.model
    assert env["X"] == "Y"  # from cfg.backend.env
    assert env["A"] == "B"  # from compute.job_defaults


def test_submit_job_merges_resources_from_defaults_plan_and_overrides(cfg_stub):
    swarm = make_swarm(cfg_stub)
    with swarm:
        pass

    class DummyJob:
        name = "job"
        checkpoint_interval = 15

        def to_kwargs(self):
            return {}

    dep = swarm._deployment  # type: ignore[attr-defined]
    dep.compute = FakeComputeBackend(resources={"shape": "gpu.1x", "cpu": 2})

    swarm._plan.job_resources = {"shape": "gpu.2x", "mem": "10G"}  # type: ignore[attr-defined]

    swarm.submit_job(
        DummyJob(),
        run=JobRunSpec(
            input_path=Path("/tmp/in.parquet"),
            output_path=Path("/tmp/out.parquet"),
            detach=False,
            job_resources={"cpu": 8},
        ),
    )

    call = dep.run_calls[-1]
    assert call["resources"] == {"shape": "gpu.2x", "cpu": 8, "mem": "10G"}


def test_submit_job_returns_handle_when_not_detached(cfg_stub):
    swarm = make_swarm(cfg_stub)
    with swarm:
        pass

    class Job:
        name = "job"
        checkpoint_interval = 10

        def to_kwargs(self):
            return {}

    out = swarm.submit_job(
        Job(),
        run=JobRunSpec(
            input_path=Path("/tmp/in.parquet"),
            output_path=Path("/tmp/out.parquet"),
            detach=False,
        ),
    )
    assert isinstance(out, JobHandle)
    assert out.status == JobStatus.PENDING


def test_submit_job_ray_requires_ray_address(cfg_stub, monkeypatch):
    """Fail fast when submitting a Ray job without a ray address."""
    swarm = make_swarm(cfg_stub)
    with swarm:
        pass

    class Job:
        name = "job"
        checkpoint_interval = 10
        data_backend = "ray"

        def to_kwargs(self):
            return {"data_backend": "ray", "id_column_name": "doc_id"}

    dep = swarm._deployment  # type: ignore[attr-defined]
    dep.compute = FakeComputeBackend()

    monkeypatch.delenv("DOMYN_SWARM_RAY_ADDRESS", raising=False)
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    # Also ensure swarm/backend envs don't provide it.
    cfg_stub.backend.env = {}

    with pytest.raises(ValueError, match="explicit ray address"):
        swarm.submit_job(
            Job(),
            run=JobRunSpec(
                input_path=Path("/tmp/in.parquet"),
                output_path=Path("/tmp/out.parquet"),
            ),
        )
    assert dep.run_calls == []


def test_submit_job_ray_forwards_ray_address(cfg_stub, monkeypatch):
    """Forward ray address into env and the in-cluster runner args."""
    swarm = make_swarm(cfg_stub)
    with swarm:
        pass

    class Job:
        name = "job"
        checkpoint_interval = 10
        data_backend = "ray"

        def to_kwargs(self):
            return {"data_backend": "ray", "id_column_name": "doc_id"}

    dep = swarm._deployment  # type: ignore[attr-defined]
    dep.compute = FakeComputeBackend()

    monkeypatch.delenv("DOMYN_SWARM_RAY_ADDRESS", raising=False)
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    cfg_stub.backend.env = {}

    swarm.submit_job(
        Job(),
        run=JobRunSpec(
            input_path=Path("/tmp/in.parquet"),
            output_path=Path("/tmp/out.parquet"),
            ray_address="ray://head:10001",
        ),
    )

    call = dep.run_calls[-1]
    assert call["env"]["DOMYN_SWARM_RAY_ADDRESS"] == "ray://head:10001"
    assert any(arg == "--ray-address=ray://head:10001" for arg in call["command"])


def test_submit_job_updates_job_record_success(cfg_stub):
    FakeStateMgr.last_created = None
    FakeStateMgr.last_updated = None

    swarm = make_swarm(cfg_stub)
    with swarm:
        pass

    class Job:
        name = "job"
        checkpoint_interval = 10

        def to_kwargs(self):
            return {}

    dep = swarm._deployment  # type: ignore[attr-defined]
    dep.run = lambda **kwargs: SimpleNamespace(
        id="jid",
        status="SUCCEEDED",
        meta={"external_id": "123.0", "pid": 7},
    )

    out = swarm.submit_job(
        Job(),
        run=JobRunSpec(
            input_path=Path("/tmp/in.parquet"),
            output_path=Path("/tmp/out.parquet"),
            detach=False,
        ),
    )
    assert isinstance(out, JobHandle)
    assert out.status == JobStatus.SUCCEEDED
    assert FakeStateMgr.last_created is not None
    assert FakeStateMgr.last_created["status"] == JobStatus.PENDING
    assert FakeStateMgr.last_updated is not None
    assert FakeStateMgr.last_updated["job_id"] == "job-1"
    assert FakeStateMgr.last_updated["status"] == JobStatus.SUCCEEDED
    assert FakeStateMgr.last_updated["external_id"] == "123.0"


def test_submit_job_updates_job_record_failed_on_exception(cfg_stub):
    FakeStateMgr.last_created = None
    FakeStateMgr.last_updated = None

    swarm = make_swarm(cfg_stub)
    with swarm:
        pass

    class Job:
        name = "job"
        checkpoint_interval = 10

        def to_kwargs(self):
            return {}

    dep = swarm._deployment  # type: ignore[attr-defined]

    def fail_run(**kwargs):
        raise RuntimeError("boom")

    dep.run = fail_run

    with pytest.raises(RuntimeError, match="boom"):
        swarm.submit_job(
            Job(),
            run=JobRunSpec(
                input_path=Path("/tmp/in.parquet"),
                output_path=Path("/tmp/out.parquet"),
                detach=False,
            ),
        )

    assert FakeStateMgr.last_created is not None
    assert FakeStateMgr.last_updated is not None
    assert FakeStateMgr.last_updated["status"] == JobStatus.FAILED
    assert "boom" in FakeStateMgr.last_updated["error"]


def test_submit_script_updates_job_record_success(cfg_stub, tmp_path):
    FakeStateMgr.last_created = None
    FakeStateMgr.last_updated = None

    swarm = make_swarm(cfg_stub)
    with swarm:
        pass

    script = tmp_path / "script.py"
    script.write_text("print('ok')\n")

    dep = swarm._deployment  # type: ignore[attr-defined]
    dep.run = lambda **kwargs: SimpleNamespace(
        id="sid",
        status="SUCCEEDED",
        meta={"external_id": "456.0", "pid": 8},
    )

    out = swarm.submit_script(script_path=script, detach=False)
    assert isinstance(out, JobHandle)
    assert out.status == JobStatus.SUCCEEDED
    assert FakeStateMgr.last_created is not None
    assert FakeStateMgr.last_created["kind"] == "script"
    assert FakeStateMgr.last_updated is not None
    assert FakeStateMgr.last_updated["status"] == JobStatus.SUCCEEDED
    assert FakeStateMgr.last_updated["external_id"] == "456.0"


def test_submit_script_job_resources_override_defaults(cfg_stub, tmp_path):
    swarm = make_swarm(cfg_stub)
    with swarm:
        pass

    script = tmp_path / "script.py"
    script.write_text("print('ok')\n")

    dep = swarm._deployment  # type: ignore[attr-defined]
    dep.compute = FakeComputeBackend(resources={"mem": "0", "cpus_per_task": 4})

    swarm.submit_script(script_path=script, detach=False, job_resources={"mem": "64G"})

    assert dep.run_calls[-1]["resources"] == {"mem": "64G", "cpus_per_task": 4}


def test_cleanup_calls_deployment_down_when_handle_present(cfg_stub):
    swarm = make_swarm(cfg_stub)
    with swarm:
        pass
    dep = swarm._deployment  # type: ignore[attr-defined]
    swarm.cleanup()
    assert dep.down_calls == [swarm.serving_handle.id]


def test_delete_record_calls_state_mgr_delete(cfg_stub):
    swarm = make_swarm(cfg_stub)
    swarm._delete_record()
    assert FakeStateMgr.deleted == 1


def test_from_state_builds_the_swarm_from_the_stored_record(monkeypatch):
    seen = {}

    def _from_record(cls, swarm_payload, cfg_payload, handle_payload):
        seen["payloads"] = (swarm_payload, cfg_payload, handle_payload)
        return "swarm"

    monkeypatch.setattr(DomynLLMSwarm, "from_record", classmethod(_from_record))
    assert DomynLLMSwarm.from_state(deployment_name="name") == "swarm"
    assert FakeStateMgr.record == "name"
    assert seen["payloads"] == ({"name": "name"}, {"cfg": 1}, {"handle": 1})


def test_make_compute_backend_slurm_happy_path(tmp_path):
    # `_make_compute_backend` now just delegates to `plan.make_compute_backend`;
    # exercise that delegation through a fake plan with a Slurm-shaped factory.
    class _SlurmCompute:
        def __init__(self, lb_jobid, lb_node):
            self.lb_jobid, self.lb_node = lb_jobid, lb_node

    def _compute_factory(handle):
        return _SlurmCompute(handle.meta["lb_jobid"], handle.meta["lb_node"])

    cfg = SimpleNamespace(
        name="n",
        model="m1",
        wait_endpoint_s=5,
        backend=SimpleNamespace(),
        home_directory=tmp_path,
    )
    swarm = make_swarm(cfg, fake_plan(platform="slurm", compute_factory=_compute_factory))

    # Fake handle with required metadata:
    handle = SimpleNamespace(
        id="dep", url="http://n:9000", meta={"lb_jobid": 777, "lb_node": "nodeX"}
    )
    comp = swarm._make_compute_backend(handle)
    assert isinstance(comp, _SlurmCompute)
    assert comp.lb_jobid == 777 and comp.lb_node == "nodeX"


def test_make_compute_backend_slurm_missing_meta_raises(tmp_path):
    def _compute_factory(handle):
        lb_jobid = handle.meta.get("lb_jobid")
        lb_node = handle.meta.get("lb_node")
        if not lb_jobid or not lb_node:
            raise RuntimeError(
                "Slurm serving handle is missing load-balancer metadata "
                f"(lb_jobid={lb_jobid!r}, lb_node={lb_node!r}); the endpoint "
                "is not ready."
            )
        return lb_jobid, lb_node  # pragma: no cover - unreachable in this test

    cfg = SimpleNamespace(
        name="",
        model="m1",
        wait_endpoint_s=5,
        backend=SimpleNamespace(),
        home_directory=tmp_path,
    )
    swarm = make_swarm(cfg, fake_plan(platform="slurm", compute_factory=_compute_factory))

    handle = SimpleNamespace(id="dep", url="", meta={})  # missing lb_* keys
    with pytest.raises(RuntimeError, match="lb_jobid"):
        swarm._make_compute_backend(handle)


def test_refresh_job_status_updates_record_from_probe(cfg_stub, monkeypatch):
    swarm = make_swarm(cfg_stub)
    state = {
        "job_id": "job-1",
        "deployment_name": "my-swarm",
        "provider": "slurm",
        "kind": "step",
        "status": "PENDING",
        "raw_status": None,
        "external_id": "123.0",
        "name": "job",
        "command": None,
        "resources": None,
        "log_paths": None,
        "error": None,
        "creation_dt": "2026-01-01T00:00:00",
        "update_dt": "2026-01-01T00:00:00",
    }

    monkeypatch.setattr(
        mod.SwarmStateManager,
        "get_job",
        classmethod(lambda cls, job_id: dict(state)),
        raising=False,
    )

    def _update_job(cls, job_id: str, **kwargs):
        if "status" in kwargs and kwargs["status"] is not None:
            status_value = kwargs["status"]
            state["status"] = status_value.value if hasattr(status_value, "value") else status_value
        if "raw_status" in kwargs and kwargs["raw_status"] is not None:
            state["raw_status"] = kwargs["raw_status"]
        if "external_id" in kwargs and kwargs["external_id"] is not None:
            state["external_id"] = kwargs["external_id"]
        if "error" in kwargs:
            state["error"] = kwargs["error"]

    monkeypatch.setattr(
        mod.SwarmStateManager, "update_job", classmethod(_update_job), raising=False
    )

    class _Compute:
        def probe(self, handle):
            return JobProbe(status=JobStatus.RUNNING, raw_status="RUNNING", source="slurm")

    swarm._deployment.compute = _Compute()  # type: ignore[attr-defined]
    out = swarm.refresh_job_status("job-1")
    assert out["status"] == "RUNNING"
    assert out["raw_status"] == "RUNNING"
    assert out["refresh_source"] == "slurm"
    assert out["refresh_error"] is None


def test_refresh_job_status_without_external_id_skips_probe(cfg_stub, monkeypatch):
    swarm = make_swarm(cfg_stub)
    row = {
        "job_id": "job-1",
        "deployment_name": "my-swarm",
        "provider": "slurm",
        "kind": "step",
        "status": "PENDING",
        "raw_status": None,
        "external_id": None,
        "name": "job",
        "command": None,
        "resources": None,
        "log_paths": None,
        "error": None,
        "creation_dt": "2026-01-01T00:00:00",
        "update_dt": "2026-01-01T00:00:00",
    }

    def _get_job(cls, job_id):
        return dict(row)

    monkeypatch.setattr(mod.SwarmStateManager, "get_job", classmethod(_get_job), raising=False)

    class _Compute:
        def probe(self, handle):
            raise AssertionError("probe should not be called without external_id")

    swarm._deployment.compute = _Compute()  # type: ignore[attr-defined]
    out = swarm.refresh_job_status("job-1")
    assert out["status"] == "PENDING"
    assert out["refresh_source"] == "db"
    assert "Missing external_id" in out["refresh_error"]


def test_refresh_job_status_probe_error_is_best_effort(cfg_stub, monkeypatch):
    swarm = make_swarm(cfg_stub)
    state = {
        "job_id": "job-1",
        "deployment_name": "my-swarm",
        "provider": "slurm",
        "kind": "step",
        "status": "RUNNING",
        "raw_status": "RUNNING",
        "external_id": "123.0",
        "name": "job",
        "command": None,
        "resources": None,
        "log_paths": None,
        "error": None,
        "creation_dt": "2026-01-01T00:00:00",
        "update_dt": "2026-01-01T00:00:00",
    }
    monkeypatch.setattr(
        mod.SwarmStateManager,
        "get_job",
        classmethod(lambda cls, job_id: dict(state)),
        raising=False,
    )

    def _update_job(cls, job_id: str, **kwargs):
        if "error" in kwargs:
            state["error"] = kwargs["error"]

    monkeypatch.setattr(
        mod.SwarmStateManager, "update_job", classmethod(_update_job), raising=False
    )

    class _Compute:
        def probe(self, handle):
            raise RuntimeError("scheduler unavailable")

    swarm._deployment.compute = _Compute()  # type: ignore[attr-defined]
    out = swarm.refresh_job_status("job-1")
    assert out["status"] == "RUNNING"
    assert out["refresh_source"] == "backend"
    assert "scheduler unavailable" in out["refresh_error"]


def test_status_reports_unknown_before_deployment(cfg_stub, mocker):
    """A swarm that was never deployed reports UNKNOWN rather than raising."""
    swarm = make_swarm(cfg_stub)
    swarm._deployment_cache = Deployment(serving=mocker.Mock(), compute=mocker.Mock())

    status = swarm.status()

    assert status.phase is ServingPhase.UNKNOWN


def test_status_keeps_known_endpoint_when_backend_reports_none(cfg_stub, mocker):
    """A recovered swarm still reports the endpoint it knows about."""
    swarm = make_swarm(cfg_stub)
    swarm.endpoint = "http://recovered:9000"
    swarm._deployment_cache = Deployment(serving=mocker.Mock(), compute=mocker.Mock())

    status = swarm.status()

    assert status.phase is ServingPhase.UNKNOWN
    assert status.url == "http://recovered:9000"


# ---------------------------
# Startup failure must not strand the allocation
# ---------------------------


def test_failed_readiness_tears_down_the_allocation(cfg_stub):
    """A readiness failure releases the resources `up` already allocated."""
    swarm = make_swarm(cfg_stub)
    dep = swarm._deployment  # type: ignore[attr-defined]
    dep.wait_ready = lambda *a, **k: (_ for _ in ()).throw(TimeoutError("endpoint never came up"))

    with pytest.raises(TimeoutError, match="endpoint never came up"), swarm:
        pass

    assert dep.down_calls == ["My_Swarm"], "the allocation from up() was never released"


def test_failed_readiness_persists_state_before_failing(cfg_stub):
    """State is written as soon as resources exist, so `down` can find them."""
    swarm = make_swarm(cfg_stub)
    dep = swarm._deployment  # type: ignore[attr-defined]
    dep.wait_ready = lambda *a, **k: (_ for _ in ()).throw(TimeoutError("boom"))

    with pytest.raises(TimeoutError), swarm:
        pass

    assert FakeStateMgr.saved >= 1, "no state record existed while resources were allocated"


def test_state_record_survives_a_failed_teardown(cfg_stub):
    """If teardown also fails, the record stays so `domyn-swarm down` can retry."""
    swarm = make_swarm(cfg_stub)
    dep = swarm._deployment  # type: ignore[attr-defined]
    dep.wait_ready = lambda *a, **k: (_ for _ in ()).throw(TimeoutError("boom"))
    dep.down = lambda handle: (_ for _ in ()).throw(RuntimeError("scancel unavailable"))

    with pytest.raises(TimeoutError, match="boom"), swarm:
        pass

    assert FakeStateMgr.deleted == 0, "record was dropped while resources may still exist"


def test_failed_creation_propagates_without_teardown(cfg_stub):
    """When `up` itself fails there is nothing allocated to release."""
    swarm = make_swarm(cfg_stub)
    dep = swarm._deployment  # type: ignore[attr-defined]
    dep.up = lambda name, ctx: (_ for _ in ()).throw(RuntimeError("submit rejected"))

    with pytest.raises(RuntimeError, match="submit rejected"), swarm:
        pass

    assert dep.down_calls == []


def test_keyboard_interrupt_leaves_teardown_to_the_caller(cfg_stub):
    """Ctrl-C is a user decision: the CLI asks whether to cancel, so don't pre-empt it."""
    swarm = make_swarm(cfg_stub)
    dep = swarm._deployment  # type: ignore[attr-defined]
    dep.wait_ready = lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt())

    with pytest.raises(KeyboardInterrupt), swarm:
        pass

    assert dep.down_calls == []
    assert swarm.serving_handle is not None, "handle must survive so the CLI can tear it down"


def test_submit_persists_the_record_without_waiting(cfg_stub):
    swarm = make_swarm(cfg_stub)
    dep = swarm._deployment  # type: ignore[attr-defined]
    dep.wait_ready = lambda *a, **k: pytest.fail("_submit must not wait")

    swarm._submit()

    assert FakeStateMgr.saved == 1
    assert swarm.serving_handle is not None
    assert swarm.endpoint is None


def test_await_ready_without_cleanup_keeps_the_allocation_on_failure(cfg_stub):
    swarm = make_swarm(cfg_stub)
    dep = swarm._deployment  # type: ignore[attr-defined]
    swarm.serving_handle = SimpleNamespace(id="ep", url=None, meta={})
    dep.wait_ready = lambda *a, **k: (_ for _ in ()).throw(TimeoutError("boom"))

    with pytest.raises(TimeoutError, match="boom"):
        swarm._await_ready(cleanup_on_failure=False)

    assert dep.down_calls == []
    assert FakeStateMgr.deleted == 0


def test_await_ready_on_an_adopted_swarm_updates_endpoint_and_persists(cfg_stub):
    swarm = make_swarm(cfg_stub)
    swarm.serving_handle = ServingHandle(id="ep", url=None, meta={"name": "ep"})

    swarm._await_ready(cleanup_on_failure=False)

    assert swarm.endpoint == "http://ready:9000"
    assert swarm.serving_handle is not None
    assert swarm.serving_handle.url == "http://ready:9000"
    assert FakeStateMgr.saved == 1


def test_cleanup_is_idempotent(cfg_stub):
    """Tearing down twice must not issue a second cancel against the platform."""
    swarm = make_swarm(cfg_stub)
    dep = swarm._deployment  # type: ignore[attr-defined]
    swarm.serving_handle = SimpleNamespace(id="ep", url="http://x", meta={})

    swarm.cleanup()
    swarm.cleanup()

    assert dep.down_calls == ["ep"]


# ---------------------------
# num_threads -> num_shards
# ---------------------------


def _shard_job_stub():
    """Minimal job object with the surface `submit_job` needs."""

    class DummyJob:
        name = "job"
        checkpoint_interval = 15

        def to_kwargs(self):
            return {"alpha": 1}

    return DummyJob()


def test_submit_job_accepts_num_shards(cfg_stub):
    """The value is a shard count, so that is what the parameter is called."""
    swarm = make_swarm(cfg_stub)
    swarm.endpoint = "http://ep:9000"
    swarm.serving_handle = SimpleNamespace(id="ep", url="http://ep:9000", meta={})
    dep = swarm._deployment  # type: ignore[attr-defined]
    dep.compute = FakeComputeBackend()

    swarm.submit_job(
        _shard_job_stub(),
        run=JobRunSpec(
            input_path=Path("/tmp/in.parquet"),
            output_path=Path("/tmp/out.parquet"),
            num_shards=4,
        ),
    )

    command = dep.run_calls[-1]["command"]
    assert "--num-shards=4" in command


def test_submit_job_num_threads_still_works_but_warns(cfg_stub):
    """The old name keeps working for one release, with a warning."""
    swarm = make_swarm(cfg_stub)
    swarm.endpoint = "http://ep:9000"
    swarm.serving_handle = SimpleNamespace(id="ep", url="http://ep:9000", meta={})
    dep = swarm._deployment  # type: ignore[attr-defined]
    dep.compute = FakeComputeBackend()

    with pytest.warns(DeprecationWarning, match="num_shards"):
        swarm.submit_job(
            _shard_job_stub(),
            run=JobRunSpec(
                input_path=Path("/tmp/in.parquet"),
                output_path=Path("/tmp/out.parquet"),
                num_threads=4,
            ),
        )

    command = dep.run_calls[-1]["command"]
    assert "--num-shards=4" in command


# ---------------------------
# submit_job(run=JobRunSpec(...))
# ---------------------------


def test_submit_job_accepts_run_spec_without_warning(cfg_stub, recwarn):
    """The spec form is the supported path: no warning at all."""
    swarm = make_swarm(cfg_stub)
    swarm.endpoint = "http://ep:9000"
    swarm.serving_handle = SimpleNamespace(id="ep", url="http://ep:9000", meta={})
    dep = swarm._deployment  # type: ignore[attr-defined]
    dep.compute = FakeComputeBackend()

    run = JobRunSpec(
        input_path=Path("/tmp/in.parquet"),
        output_path=Path("/tmp/out.parquet"),
        num_shards=3,
        shard_output=True,
        detach=True,
        limit=7,
        checkpoint_dir=Path("/tmp/.ckpt"),
        checkpoint_interval=11,
        no_resume=True,
        no_checkpointing=True,
        runner="polars",
        engine="polars",
        shard_mode="index",
        global_resume=True,
        job_resources={"cpu": 4},
        checkpoint_tag="tag-1",
        ray_address=None,
    )

    handle = swarm.submit_job(_shard_job_stub(), run=run)

    assert not [w for w in recwarn.list if issubclass(w.category, DeprecationWarning)]
    assert handle.pid == 4321

    call = dep.run_calls[-1]
    cmd = call["command"]
    assert "--num-shards=3" in cmd
    assert "--shard-output" in cmd
    assert "--limit=7" in cmd
    assert f"--checkpoint-dir={Path('/tmp/.ckpt')}" in cmd
    assert "--checkpoint-interval=11" in cmd
    assert "--no-resume" in cmd
    assert "--no-checkpointing" in cmd
    assert "--runner=polars" in cmd
    assert "--engine=polars" in cmd
    assert "--shard-mode=index" in cmd
    assert "--global-resume" in cmd
    assert "--checkpoint-tag=tag-1" in cmd
    assert call["resources"]["cpu"] == 4
    assert call["detach"] is True


def test_submit_job_run_spec_checkpoint_dir_defaults_when_none(cfg_stub):
    """A spec with no checkpoint_dir falls back to swarm_dir/checkpoints."""
    swarm = make_swarm(cfg_stub)
    swarm.endpoint = "http://ep:9000"
    swarm.serving_handle = SimpleNamespace(id="ep", url="http://ep:9000", meta={})
    dep = swarm._deployment  # type: ignore[attr-defined]
    dep.compute = FakeComputeBackend()

    run = JobRunSpec(input_path=Path("/tmp/in.parquet"), output_path=Path("/tmp/out.parquet"))
    swarm.submit_job(_shard_job_stub(), run=run)

    cmd = dep.run_calls[-1]["command"]
    expected = swarm.swarm_dir / "checkpoints"
    assert f"--checkpoint-dir={expected}" in cmd


def test_submit_job_requires_run_spec(cfg_stub):
    swarm = make_swarm(cfg_stub)
    swarm.endpoint = "http://ep:9000"
    swarm.serving_handle = SimpleNamespace(id="ep", url="http://ep:9000", meta={})
    dep = swarm._deployment  # type: ignore[attr-defined]
    dep.compute = FakeComputeBackend()

    with pytest.raises(TypeError, match="run"):
        swarm.submit_job(_shard_job_stub())  # type: ignore[call-arg]


def test_submit_job_rejects_flat_run_parameters(cfg_stub):
    """Flat run parameters warned through 0.33 and are now an error."""
    swarm = make_swarm(cfg_stub)
    swarm.endpoint = "http://ep:9000"
    swarm.serving_handle = SimpleNamespace(id="ep", url="http://ep:9000", meta={})
    dep = swarm._deployment  # type: ignore[attr-defined]
    dep.compute = FakeComputeBackend()

    with pytest.raises(TypeError, match="input_path"):
        swarm.submit_job(  # type: ignore[call-arg]
            _shard_job_stub(),
            input_path=Path("/tmp/in.parquet"),
            output_path=Path("/tmp/out.parquet"),
        )

    assert dep.run_calls == []


def test_submit_job_run_spec_str_checkpoint_dir_still_works(cfg_stub):
    """A `str` `checkpoint_dir` passed straight into `JobRunSpec`, bypassing
    its `Path | None` static type, is normalized too."""
    swarm = make_swarm(cfg_stub)
    swarm.endpoint = "http://ep:9000"
    swarm.serving_handle = SimpleNamespace(id="ep", url="http://ep:9000", meta={})
    dep = swarm._deployment  # type: ignore[attr-defined]
    dep.compute = FakeComputeBackend()

    run = JobRunSpec(
        input_path=Path("/tmp/in.parquet"),
        output_path=Path("/tmp/out.parquet"),
        checkpoint_dir="/tmp/str-ckpt",  # type: ignore[arg-type]
    )
    swarm.submit_job(_shard_job_stub(), run=run)

    cmd = dep.run_calls[-1]["command"]
    assert f"--checkpoint-dir={Path('/tmp/str-ckpt')}" in cmd
