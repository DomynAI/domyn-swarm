# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from domyn_swarm.backends.slurm.driver import _get_device_slices


def test_get_devices_slices():
    gpus_per_node = 8
    gpus_per_replica = 2
    slices = _get_device_slices(gpus_per_node, gpus_per_replica)

    expected_slices = ["0,1", "2,3", "4,5", "6,7"]
    assert slices == expected_slices

    # Test with gpus_per_node not divisible by gpus_per_replica
    gpus_per_node = 9
    slices = _get_device_slices(gpus_per_node, gpus_per_replica)
    expected_slices = ["0,1", "2,3", "4,5", "6,7", "8"]
    assert slices == expected_slices

    gpus_per_node = 4
    gpus_per_replica = 4
    slices = _get_device_slices(gpus_per_node, gpus_per_replica)
    expected_slices = ["0,1,2,3"]
    assert slices == expected_slices
