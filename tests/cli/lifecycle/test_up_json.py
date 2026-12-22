# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""``domyn-swarm up -o json`` keeps stdout to one JSON object."""

import json
import logging
import sys

from click import unstyle
from rich.console import Console
from typer.testing import CliRunner

import domyn_swarm.cli.main as main

runner = CliRunner()

LOG_LINE = "provisioning replicas"
CONSOLE_LINE = "console banner"


class _Swarm:
    name = "swarm-abc123"

    def __init__(self, enter_error: BaseException | None = None):
        self._enter_error = enter_error
        self.down_calls = 0

    def __enter__(self):
        if self._enter_error is not None:
            raise self._enter_error
        logging.getLogger("domyn_swarm").warning(LOG_LINE)
        Console().print(CONSOLE_LINE)
        return self

    def __exit__(self, *exc):
        return False

    def down(self):
        self.down_calls += 1


def _patch(monkeypatch, swarm, payload=None):
    monkeypatch.setattr(main, "_load_swarm_config", lambda *a, **k: object())
    monkeypatch.setattr(main, "DomynLLMSwarm", lambda **kwargs: swarm)
    monkeypatch.setattr("domyn_swarm.core.status_report.collect_status_inputs", lambda s, n: None)
    monkeypatch.setattr(
        "domyn_swarm.core.status_report.build_status_payload",
        lambda name, s, inputs: payload or {"schema_version": 1, "name": name},
    )


def _up(*args, input="n\n"):
    return runner.invoke(main.app, ["up", "-c", "-", *args], input=input)


def test_json_output_is_the_only_thing_on_stdout(monkeypatch, disable_autoupgrade):
    _patch(monkeypatch, _Swarm())

    result = _up("-o", "json")

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["name"] == "swarm-abc123"
    assert payload["reused"] is False
    assert list(payload)[-1] == "reused"
    assert CONSOLE_LINE in unstyle(result.stderr)


def test_json_output_stays_clean_on_a_tty(monkeypatch, disable_autoupgrade):
    _patch(monkeypatch, _Swarm())
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)

    result = _up("-o", "JSON")

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["reused"] is False
    assert CONSOLE_LINE not in result.stdout


def test_interrupt_prompts_on_stderr_and_prints_nothing_on_stdout(monkeypatch, disable_autoupgrade):
    swarm = _Swarm(enter_error=KeyboardInterrupt())
    _patch(monkeypatch, swarm)

    result = _up("-o", "json", input="n\n")

    assert result.exit_code == 1
    assert result.stdout == ""
    assert "Cancel the swarm allocation?" in result.stderr
    assert swarm.down_calls == 0


def test_text_mode_interrupt_declined_keeps_exit_0(monkeypatch, disable_autoupgrade):
    swarm = _Swarm(enter_error=KeyboardInterrupt())
    _patch(monkeypatch, swarm)

    result = _up(input="n\n")

    assert result.exit_code == 0
    assert swarm.down_calls == 0


def test_interrupt_cancel_cleans_up_without_stdout(monkeypatch, disable_autoupgrade):
    swarm = _Swarm(enter_error=KeyboardInterrupt())
    _patch(monkeypatch, swarm)

    result = _up("-o", "json", input="y\n")

    assert result.exit_code != 0
    assert result.stdout == ""
    assert swarm.down_calls == 1


def test_text_mode_off_a_tty_still_prints_only_the_name(monkeypatch, disable_autoupgrade):
    _patch(monkeypatch, _Swarm())

    result = _up()

    assert result.exit_code == 0
    assert result.stdout.strip().endswith("swarm-abc123")
    assert "schema_version" not in result.stdout


def test_unknown_output_format_is_a_usage_error(monkeypatch, disable_autoupgrade):
    _patch(monkeypatch, _Swarm())

    result = _up("-o", "yaml")

    assert result.exit_code == 2
