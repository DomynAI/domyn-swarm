# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import pytest

from domyn_swarm.core.resolve import select_deployment
from domyn_swarm.core.swarm import DomynLLMSwarm
from domyn_swarm.exceptions import AmbiguousDeploymentError, NoQualifyingDeploymentError

NOW = datetime(2026, 12, 21, tzinfo=UTC)


def _p(
    name: str,
    *,
    ready: bool = True,
    expires: str | None = "2026-12-25T00:00:00+00:00",
    fp: str = "v1:aaaa",
    started: str = "2026-12-20T00:00:00+00:00",
) -> dict:
    return {
        "name": name,
        "ready": ready,
        "phase": "running" if ready else "pending",
        "started_at": started,
        "expires_at": expires,
        "fingerprint": fp,
    }


def _ordered(payloads: list[dict], reverse: bool) -> list[dict]:
    return payloads[::-1] if reverse else payloads


def _select(payloads: list[dict], **kwargs) -> dict:
    return select_deployment(payloads, base_name="judge", now=NOW, **kwargs)


@pytest.mark.parametrize("reverse", [False, True])
def test_selects_latest_expiry(reverse):
    chosen = _select(_ordered([_p("a"), _p("b", expires="2026-12-23T00:00:00+00:00")], reverse))
    assert chosen["name"] == "a"


@pytest.mark.parametrize("reverse", [False, True])
def test_null_expiry_wins(reverse):
    assert _select(_ordered([_p("a", expires=None), _p("b")], reverse))["name"] == "a"


@pytest.mark.parametrize("reverse", [False, True])
def test_equal_expiry_prefers_later_start(reverse):
    newer = _p("a", started="2026-12-20T00:00:00+00:00")
    older = _p("b", started="2026-12-19T00:00:00+00:00")
    assert _select(_ordered([newer, older], reverse))["name"] == "a"


def test_skips_not_ready():
    chosen = _select([_p("a"), _p("b", ready=False, expires=None)])
    assert chosen["name"] == "a"


def test_not_ready_reason_names_phase():
    with pytest.raises(NoQualifyingDeploymentError) as e:
        _select([_p("a", ready=False)])
    assert e.value.reasons == {"a": "not ready (phase pending)"}
    assert "judge" in str(e.value)
    assert "a: not ready" in str(e.value)


def test_min_ttl_filters():
    with pytest.raises(NoQualifyingDeploymentError) as e:
        _select([_p("a")], min_ttl=timedelta(days=5))
    assert "expires 2026-12-25T00:00:00+00:00" in e.value.reasons["a"]
    assert "2026-12-26T00:00:00+00:00" in e.value.reasons["a"]


def test_min_ttl_keeps_null_expiry():
    assert _select([_p("a", expires=None)], min_ttl=timedelta(days=30))["name"] == "a"


def test_fingerprint_filters():
    chosen = _select([_p("a", fp="v1:bbbb"), _p("b")], fingerprint="v1:bbbb")
    assert chosen["name"] == "a"


def test_fingerprint_mismatch_reason():
    with pytest.raises(NoQualifyingDeploymentError) as e:
        _select([_p("a")], fingerprint="v1:bbbb")
    assert e.value.reasons == {"a": "fingerprint v1:aaaa does not match"}


def test_mixed_fingerprints_without_filter_is_ambiguous():
    with pytest.raises(AmbiguousDeploymentError) as e:
        _select([_p("a"), _p("b", fp="v1:bbbb")])
    assert e.value.fingerprints == {"v1:aaaa": ["a"], "v1:bbbb": ["b"]}
    assert "v1:bbbb: b" in str(e.value)


def test_stale_other_fingerprint_does_not_block():
    stale = _p("a", fp="v1:bbbb", expires="2026-12-21T01:00:00+00:00")
    chosen = _select([_p("b"), stale], min_ttl=timedelta(days=1))
    assert chosen["name"] == "b"


def test_not_ready_other_fingerprint_does_not_block():
    unready = _p("a", ready=False, fp="v1:bbbb")
    assert _select([_p("b"), unready])["name"] == "b"


def test_expiry_exactly_at_required_time_qualifies():
    exact = _p("a", expires="2026-12-22T00:00:00+00:00")
    assert _select([exact], min_ttl=timedelta(days=1))["name"] == "a"


def test_no_candidates_raises():
    with pytest.raises(NoQualifyingDeploymentError) as e:
        _select([])
    assert e.value.reasons == {}


def _stub_candidates(monkeypatch, swarms: dict, payloads: dict) -> None:
    monkeypatch.setattr(
        "domyn_swarm.core.state.state_manager.SwarmStateManager.list_by_base_name",
        lambda base_name: list(swarms),
    )
    monkeypatch.setattr(DomynLLMSwarm, "from_state", classmethod(lambda cls, n: swarms[n]))
    monkeypatch.setattr(
        "domyn_swarm.core.status_report.collect_status_inputs", lambda swarm, name: None
    )
    monkeypatch.setattr(
        "domyn_swarm.core.status_report.build_status_payload",
        lambda name, swarm, inputs: payloads[name],
    )


def test_resolve_returns_selected_swarm(monkeypatch):
    swarms = {"judge-a": MagicMock(name="swarm-a"), "judge-b": MagicMock(name="swarm-b")}
    payloads = {
        "judge-a": _p("judge-a", ready=False),
        "judge-b": _p("judge-b", expires=None),
    }
    _stub_candidates(monkeypatch, swarms, payloads)

    swarm, payload = DomynLLMSwarm.resolve("judge")

    assert swarm is swarms["judge-b"]
    assert payload["name"] == "judge-b"


def test_resolve_forwards_min_ttl(monkeypatch):
    soon = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    _stub_candidates(
        monkeypatch, {"judge-a": MagicMock()}, {"judge-a": _p("judge-a", expires=soon)}
    )

    with pytest.raises(NoQualifyingDeploymentError):
        DomynLLMSwarm.resolve("judge", min_ttl=timedelta(hours=6))


def test_resolve_forwards_fingerprint(monkeypatch):
    swarms = {"judge-a": MagicMock(), "judge-b": MagicMock()}
    payloads = {
        "judge-a": _p("judge-a", fp="v1:aaaa"),
        "judge-b": _p("judge-b", fp="v1:bbbb"),
    }
    _stub_candidates(monkeypatch, swarms, payloads)

    swarm, _ = DomynLLMSwarm.resolve("judge", fingerprint="v1:bbbb")

    assert swarm is swarms["judge-b"]


def test_resolve_skips_unloadable_records(monkeypatch):
    good = MagicMock()
    monkeypatch.setattr(
        "domyn_swarm.core.state.state_manager.SwarmStateManager.list_by_base_name",
        lambda base_name: ["broken", "ok"],
    )

    def from_state(cls, name):
        if name == "broken":
            raise ValueError("bad handle")
        return good

    monkeypatch.setattr(DomynLLMSwarm, "from_state", classmethod(from_state))
    monkeypatch.setattr(
        "domyn_swarm.core.status_report.collect_status_inputs", lambda swarm, name: None
    )
    monkeypatch.setattr(
        "domyn_swarm.core.status_report.build_status_payload",
        lambda name, swarm, inputs: _p(name),
    )

    swarm, payload = DomynLLMSwarm.resolve("judge")

    assert swarm is good
    assert payload["name"] == "ok"
