# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from importlib import resources
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import typer

from domyn_swarm.cli import monitor as monitor_mod
from domyn_swarm.cli.monitor import build_prometheus_url, resolve_grafatui_argv


def _swarm(endpoint="http://lbnode:9000", enabled=True, route="/prometheus"):
    mon = SimpleNamespace(enabled=enabled, route_prefix=route)
    ep = SimpleNamespace(monitoring=mon)
    backend = SimpleNamespace(endpoint=ep)
    cfg = SimpleNamespace(backend=backend, name="my-swarm", model="Qwen/Qwen3-32B", replicas=16)
    return SimpleNamespace(endpoint=endpoint, cfg=cfg)


def test_build_prometheus_url_joins_route_prefix():
    assert build_prometheus_url(_swarm()) == "http://lbnode:9000/prometheus"


def test_build_prometheus_url_strips_trailing_slash():
    assert (
        build_prometheus_url(_swarm(endpoint="http://lbnode:9000/"))
        == "http://lbnode:9000/prometheus"
    )


def test_resolve_argv_includes_dashboard(tmp_path):
    dash = tmp_path / "vllm.json"
    dash.write_text("{}")
    argv = resolve_grafatui_argv("http://x/prometheus", dashboard=dash, extra=["--range", "1h"])
    assert argv[0] == "grafatui"
    assert "--prometheus-url" in argv and "http://x/prometheus" in argv
    assert "--grafana-json" in argv and str(dash) in argv
    assert "--range" in argv and "1h" in argv


def test_resolve_argv_without_dashboard():
    argv = resolve_grafatui_argv("http://x/prometheus", dashboard=None, extra=[])
    assert "--grafana-json" not in argv


def test_monitor_uses_custom_dashboard(monkeypatch, tmp_path):
    swarm = _swarm()
    custom = tmp_path / "custom.json"
    custom.write_text("{}")

    from domyn_swarm.core.swarm import DomynLLMSwarm

    monkeypatch.setattr(
        DomynLLMSwarm, "from_state", classmethod(lambda cls, deployment_name: swarm)
    )
    monkeypatch.setattr(monitor_mod.shutil, "which", lambda _: "/usr/bin/grafatui")
    captured: dict = {}
    monkeypatch.setattr(monitor_mod.os, "execvp", lambda f, argv: captured.update(argv=argv))

    monitor_mod.monitor("some-swarm", dashboard=custom)

    assert "--grafana-json" in captured["argv"]
    assert str(custom) in captured["argv"]


def test_monitor_rejects_missing_custom_dashboard(monkeypatch, tmp_path):
    swarm = _swarm()

    from domyn_swarm.core.swarm import DomynLLMSwarm

    monkeypatch.setattr(
        DomynLLMSwarm, "from_state", classmethod(lambda cls, deployment_name: swarm)
    )
    monkeypatch.setattr(monitor_mod.shutil, "which", lambda _: "/usr/bin/grafatui")

    with pytest.raises(typer.Exit) as ei:
        monitor_mod.monitor("some-swarm", dashboard=tmp_path / "missing.json")
    assert ei.value.exit_code == 2


def test_resolve_argv_emits_variables():
    argv = resolve_grafatui_argv(
        "http://x/prometheus",
        dashboard=None,
        extra=[],
        variables={"swarm": "my-swarm", "replicas": "16"},
    )
    assert argv.count("--var") == 2
    assert "swarm=my-swarm" in argv
    assert "replicas=16" in argv


def test_monitor_autofills_and_overrides_variables(monkeypatch):
    swarm = _swarm()

    from domyn_swarm.core.swarm import DomynLLMSwarm

    monkeypatch.setattr(
        DomynLLMSwarm, "from_state", classmethod(lambda cls, deployment_name: swarm)
    )
    monkeypatch.setattr(monitor_mod.shutil, "which", lambda _: "/usr/bin/grafatui")
    captured: dict = {}
    monkeypatch.setattr(monitor_mod.os, "execvp", lambda f, argv: captured.update(argv=argv))

    monitor_mod.monitor("some-swarm", var=["model=custom-model"])

    argv = captured["argv"]
    # Only vllm_job + replicas are auto-filled; swarm/model are NOT (by design).
    assert "vllm_job=vllm" in argv
    assert "replicas=16" in argv
    assert "swarm=my-swarm" not in argv
    assert "model=Qwen/Qwen3-32B" not in argv
    # A user-supplied --var still passes through.
    assert "model=custom-model" in argv


def test_monitor_exits_cleanly_when_endpoint_has_no_monitoring(monkeypatch):
    # Simulate a non-Slurm swarm whose endpoint lacks a `monitoring` attribute.
    endpoint = SimpleNamespace()  # no `monitoring`
    backend = SimpleNamespace(endpoint=endpoint)
    swarm = SimpleNamespace(endpoint="http://x:9000", cfg=SimpleNamespace(backend=backend))

    from domyn_swarm.core.swarm import DomynLLMSwarm

    monkeypatch.setattr(
        DomynLLMSwarm, "from_state", classmethod(lambda cls, deployment_name: swarm)
    )

    with pytest.raises(typer.Exit) as ei:
        monitor_mod.monitor("some-swarm")
    assert ei.value.exit_code == 1


def test_bundled_gpu_dashboards_valid_json():
    for name in ("gpu_nvidia_smi.json", "gpu_dcgm.json"):
        ref = resources.files("domyn_swarm.data.dashboards").joinpath(name)
        data = json.loads(ref.read_text())
        exprs = json.dumps(data)
        assert "dswarm_gpu_owner" in exprs  # each panel joins ownership


def test_bundled_gpu_dashboard_resolves_by_kind():
    p = monitor_mod._bundled_gpu_dashboard("dcgm")
    assert p is not None and p.name == "gpu_dcgm.json"
    p2 = monitor_mod._bundled_gpu_dashboard("nvidia_smi")
    assert p2 is not None and p2.name == "gpu_nvidia_smi.json"


def test_ray_panels_json_valid_and_typed():
    ref = resources.files("domyn_swarm.data.dashboards").joinpath("ray_panels.json")
    data = json.loads(ref.read_text())
    allowed = {"timeseries", "stat", "gauge", "bargauge", "table", "heatmap", "graph"}
    assert data["panels"], "expected at least one Ray panel"
    for p in data["panels"]:
        assert p["type"] in allowed
        assert p["title"] and p["gridPos"]
        assert p["targets"] and p["targets"][0]["expr"]


def test_append_ray_panels_merges_and_offsets(tmp_path):
    base = tmp_path / "vllm.json"
    base.write_text(
        json.dumps(
            {
                "title": "v",
                "panels": [
                    {
                        "type": "stat",
                        "title": "a",
                        "gridPos": {"h": 4, "w": 6, "x": 0, "y": 0},
                        "targets": [{"expr": "up"}],
                    }
                ],
            }
        )
    )
    merged_path = monitor_mod._append_ray_panels(base)
    merged = json.loads(Path(merged_path).read_text())
    titles = [p["title"] for p in merged["panels"]]
    assert "a" in titles and "Ray alive nodes" in titles
    ray_panel = next(p for p in merged["panels"] if p["title"] == "Ray alive nodes")
    assert ray_panel["gridPos"]["y"] >= 4  # offset below the base panel


def test_append_ray_panels_returns_base_unchanged_when_base_missing(tmp_path):
    missing = tmp_path / "nope.json"
    assert monitor_mod._append_ray_panels(missing) == missing


def test_monitor_appends_ray_panels_when_ray_metrics_enabled(monkeypatch, tmp_path):
    swarm = _swarm()
    swarm.cfg.backend.endpoint.monitoring.ray_metrics = SimpleNamespace(enabled=True)

    from domyn_swarm.core.swarm import DomynLLMSwarm

    monkeypatch.setattr(
        DomynLLMSwarm, "from_state", classmethod(lambda cls, deployment_name: swarm)
    )
    monkeypatch.setattr(monitor_mod.shutil, "which", lambda _: "/usr/bin/grafatui")
    captured: dict = {}
    monkeypatch.setattr(monitor_mod.os, "execvp", lambda f, argv: captured.update(argv=argv))

    monitor_mod.monitor("some-swarm")

    argv = captured["argv"]
    idx = argv.index("--grafana-json")
    merged = json.loads(Path(argv[idx + 1]).read_text())
    titles = [p["title"] for p in merged["panels"]]
    assert "Ray alive nodes" in titles


def test_monitor_skips_ray_panels_when_dashboard_overridden(monkeypatch, tmp_path):
    swarm = _swarm()
    swarm.cfg.backend.endpoint.monitoring.ray_metrics = SimpleNamespace(enabled=True)
    custom = tmp_path / "custom.json"
    custom.write_text(json.dumps({"title": "c", "panels": []}))

    from domyn_swarm.core.swarm import DomynLLMSwarm

    monkeypatch.setattr(
        DomynLLMSwarm, "from_state", classmethod(lambda cls, deployment_name: swarm)
    )
    monkeypatch.setattr(monitor_mod.shutil, "which", lambda _: "/usr/bin/grafatui")
    captured: dict = {}
    monkeypatch.setattr(monitor_mod.os, "execvp", lambda f, argv: captured.update(argv=argv))

    monitor_mod.monitor("some-swarm", dashboard=custom)

    argv = captured["argv"]
    idx = argv.index("--grafana-json")
    assert argv[idx + 1] == str(custom)
