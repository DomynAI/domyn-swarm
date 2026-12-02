# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from domyn_swarm.config.plan import DeploymentContext
from domyn_swarm.deploy.deployment import Deployment
from domyn_swarm.platform.protocols import ServingPhase


def test_run_forwards_all_arguments_to_compute_with_extras(mocker):
    serving = mocker.Mock()
    compute = mocker.Mock()
    compute.submit.return_value = SimpleNamespace(id="job-1", status="PENDING", meta={"k": "v"})
    extras = {"note": "hi"}

    dep = Deployment(serving=serving, compute=compute, extras=extras)

    out = dep.run(
        name="my-job",
        image="repo/img:tag",
        command=["python", "-m", "pkg.mod", "--arg", "v"],
        env={"ENDPOINT": "http://u", "MODEL": "m"},
        resources={"shape": "gpu.1x"},
        detach=True,
        nshards=4,
        shard_id=2,
    )

    compute.submit.assert_called_once_with(
        name="my-job",
        image="repo/img:tag",
        command=["python", "-m", "pkg.mod", "--arg", "v"],
        env={"ENDPOINT": "http://u", "MODEL": "m"},
        resources={"shape": "gpu.1x"},
        detach=True,
        nshards=4,
        shard_id=2,
        extras=extras,
    )
    assert out.id == "job-1"
    assert out.status == "PENDING"


def test_up_merges_context_extras_and_updates_deployment(mocker):
    serving = mocker.Mock()
    compute = mocker.Mock()
    handle = SimpleNamespace(id="ep1", url="http://x", meta={})
    serving.create_or_update.return_value = handle

    dep = Deployment(serving=serving, compute=compute, extras={"note": "hi"})
    ctx = DeploymentContext(serving_spec={"model": "m"}, extras={"swarm_directory": "/tmp/s"})

    out = dep.up("my-endpoint", ctx)

    serving.create_or_update.assert_called_once_with(
        "my-endpoint",
        {"model": "m"},
        extras={"note": "hi", "swarm_directory": "/tmp/s"},
    )
    assert dep.extras == {"note": "hi", "swarm_directory": "/tmp/s"}
    assert out is handle


def test_down_delegates_to_serving_delete(mocker):
    serving = mocker.Mock()
    compute = mocker.Mock()
    dep = Deployment(serving=serving, compute=compute)

    h = SimpleNamespace(id="ep1", url="http://x", meta={})
    dep.down(h)
    serving.delete.assert_called_once_with(h)


def test_context_manager_cleans_up_when_handle_set(mocker):
    serving = mocker.Mock()
    compute = mocker.Mock()
    dep = Deployment(serving=serving, compute=compute)

    h = SimpleNamespace(id="ep1", url="http://x", meta={})
    dep._handle = h

    with dep:
        # no-op inside; __exit__ should call delete
        pass

    serving.delete.assert_called_once_with(h)
    assert dep._handle is None


def test_context_manager_clears_handle_even_if_delete_raises(mocker):
    serving = mocker.Mock()
    compute = mocker.Mock()
    dep = Deployment(serving=serving, compute=compute)

    h = SimpleNamespace(id="ep2", url="http://y", meta={})
    dep._handle = h

    serving.delete.side_effect = RuntimeError("boom")

    # __exit__ does not swallow exceptions; ensure it still clears _handle
    with pytest.raises(RuntimeError, match="boom"):
        dep.__exit__(None, None, None)

    assert dep._handle is None


def test_ensure_ready_raises_without_handle(mocker):
    serving = mocker.Mock()
    compute = mocker.Mock()
    dep = Deployment(serving=serving, compute=compute)

    with pytest.raises(RuntimeError, match="No serving handle"):
        dep.ensure_ready()


def test_ensure_ready_delegates_to_serving(mocker):
    serving = mocker.Mock()
    compute = mocker.Mock()
    dep = Deployment(serving=serving, compute=compute)

    h = SimpleNamespace(id="ep3", url="http://ok", meta={})
    dep._handle = h
    serving.ensure_ready.return_value = "READY"

    out = dep.ensure_ready()
    serving.ensure_ready.assert_called_once_with(h)
    assert out == "READY"


def test_status_reports_unknown_without_handle(mocker):
    """Querying status is a question, not an assertion: no handle means UNKNOWN."""
    serving = mocker.Mock()
    compute = mocker.Mock()
    dep = Deployment(serving=serving, compute=compute)

    out = dep.status()

    assert out.phase is ServingPhase.UNKNOWN
    assert out.url is None
    serving.status.assert_not_called()


def test_status_delegates_to_serving(mocker):
    serving = mocker.Mock()
    compute = mocker.Mock()
    dep = Deployment(serving=serving, compute=compute)

    h = SimpleNamespace(id="ep4", url="http://ok", meta={})
    dep._handle = h
    st = SimpleNamespace(phase="RUNNING", url="http://ok", info={})
    serving.status.return_value = st

    out = dep.status()
    serving.status.assert_called_once_with(h)
    assert out == st
