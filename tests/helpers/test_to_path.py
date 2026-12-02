# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from domyn_swarm.helpers.io import to_path
from domyn_swarm.utils.env_path import EnvPath


def test_to_path_str():
    path_str = "/tmp/some_path"
    assert isinstance(to_path(path_str), EnvPath)


def test_to_path_envpath():
    p = EnvPath("/tmp/some_path")
    assert to_path(p) is p
