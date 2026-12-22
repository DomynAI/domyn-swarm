# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

import copy
import re

import pytest

from domyn_swarm.config.slurm import SlurmConfig, SlurmEndpointConfig
from domyn_swarm.config.swarm import DomynLLMSwarmConfig
from domyn_swarm.core.fingerprint import (
    config_fingerprint,
    serving_diff,
    serving_identity,
    stored_fingerprint,
)


def _cfg(time_limit: str = "1-00:00:00", **overrides) -> DomynLLMSwarmConfig:
    values = dict(
        name="fake",
        hf_home=".",
        model="m",
        image="/path/to/vllm.sif",
        replicas=1,
        gpus_per_node=1,
        gpus_per_replica=1,
        replicas_per_node=1,
        nodes=1,
        port=1000,
        cpus_per_task=2,
        mem_per_cpu="1GB",
        wait_endpoint_s=1200,
        backend=SlurmConfig(
            type="slurm",
            partition="p",
            account="a",
            qos="q",
            requires_ray=False,
            time_limit=time_limit,
            endpoint=SlurmEndpointConfig(
                cpus_per_task=1,
                nginx_image="/path/to/vllm.sif",
                mem="1GB",
                threads_per_core=1,
                wall_time="24:00:00",
                enable_proxy_buffering=True,
                nginx_timeout="60s",
            ),
        ),
    )
    values.update(overrides)
    return DomynLLMSwarmConfig(**values)


def test_fingerprint_format():
    assert re.fullmatch(r"v1:[0-9a-f]{16}", config_fingerprint(_cfg()))


def test_identity_serializes_image_as_str():
    identity = serving_identity(_cfg())
    assert identity["image"] == "/path/to/vllm.sif"
    assert identity["backend_type"] == "slurm"
    assert list(identity) == ["backend_type", "model", "revision", "image", "args", "env"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model", "other"),
        ("args", "--max-model-len 4096"),
        ("env", {"A": "1"}),
        ("revision", "abc"),
        ("image", "/path/to/other.sif"),
    ],
)
def test_fingerprint_changes_with_serving_fields(field, value):
    assert config_fingerprint(_cfg(**{field: value})) != config_fingerprint(_cfg())


@pytest.mark.parametrize(
    ("field", "value"), [("name", "other"), ("replicas", 4), ("wait_endpoint_s", 5)]
)
def test_fingerprint_ignores_capacity_fields(field, value):
    assert config_fingerprint(_cfg(**{field: value})) == config_fingerprint(_cfg())


def test_fingerprint_ignores_time_limit():
    assert config_fingerprint(_cfg(time_limit="1-00:00:00")) == config_fingerprint(
        _cfg(time_limit="3-00:00:00")
    )


def test_missing_env_and_empty_env_are_equivalent():
    assert config_fingerprint(_cfg(env=None)) == config_fingerprint(_cfg(env={}))
    assert serving_diff(_cfg(env=None), _cfg(env={})) == []


def test_stored_payload_without_defaulted_field_has_same_fingerprint():
    payload = _cfg().model_dump(mode="json", by_alias=True, exclude_none=True)
    payload.pop("args")
    assert stored_fingerprint(payload) == config_fingerprint(_cfg())


def test_diff_hides_env_values():
    lines = serving_diff(_cfg(env={"TOKEN": "secret"}), _cfg(env={"TOKEN": "other"}))
    assert lines == ["env.TOKEN: changed"]
    assert "secret" not in "".join(lines)


def test_diff_lists_env_keys_added_and_removed_sorted():
    lines = serving_diff(_cfg(env={"B": "1", "C": "1"}), _cfg(env={"A": "1", "C": "1"}))
    assert lines == ["env.A: added", "env.B: removed"]


def test_diff_shows_model_change():
    assert serving_diff(_cfg(model="a"), _cfg(model="b")) == ["model: 'a' -> 'b'"]


def test_diff_follows_field_order():
    lines = serving_diff(_cfg(), _cfg(args="x", model="b", revision="r"))
    assert [line.split(":")[0] for line in lines] == ["model", "revision", "args"]


def test_diff_is_empty_for_identical_configs():
    assert serving_diff(_cfg(), _cfg()) == []


def test_stored_fingerprint_leaves_the_payload_unchanged():
    payload = _cfg().model_dump(mode="json", by_alias=True, exclude_none=True)
    payload.pop("args")
    payload.pop("watchdog")
    before = copy.deepcopy(payload)

    stored_fingerprint(payload)

    assert payload == before


def test_fingerprint_golden_value():
    assert config_fingerprint(_cfg()) == "v1:4ddfc6b5a2b7d168"
