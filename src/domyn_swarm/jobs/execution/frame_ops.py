# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""Frame-type-specific operations behind the shared execution pipeline.

`run_sharded_pipeline` owns the control flow shared by every eager execution
engine; everything that depends on the concrete frame type (pandas DataFrame,
Arrow table) lives behind the `FrameOps` protocol, implemented next to each engine.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

import numpy as np

from domyn_swarm.checkpoint.store import CheckpointStore
from domyn_swarm.jobs.api.base import OutputJoinMode

T = TypeVar("T")


@dataclass(frozen=True)
class ShardSpec:
    """Per-run settings that every shard of a job shares.

    Attributes:
        input_col: Column holding the items passed to the job.
        output_cols: Output column names, or None for dict-valued outputs.
        id_col: Column holding stable row ids used for checkpoint resume.
        checkpoint_every: Flush interval, in items.
        checkpointing: Whether checkpoint state is read and written.
        output_mode: How outputs are joined back onto the input frame.
    """

    input_col: str
    output_cols: list[str] | None
    id_col: str
    checkpoint_every: int
    checkpointing: bool
    output_mode: OutputJoinMode


class FrameOps(Protocol[T]):
    """Operations the shared pipeline needs from a concrete frame type."""

    def coerce(self, data: Any, id_col: str) -> T:
        """Convert backend-native input into this adapter's frame type.

        Args:
            data: Backend-native data, or a frame already of this adapter's type.
            id_col: Column name used for stable row ids. Adapters that would
                otherwise lose the row identity during conversion (e.g. Arrow,
                whose backend conversion drops the pandas index) use this to
                preseed the id column before converting.
        """
        ...

    def column_names(self, frame: T) -> list[str]:
        """Return the frame's column names."""
        ...

    def ensure_id(self, frame: T, id_col: str) -> T:
        """Return a frame guaranteed to carry `id_col`."""
        ...

    def filter_out_ids(self, frame: T, id_col: str, done: set[Any]) -> T:
        """Drop rows whose id appears in `done`."""
        ...

    def shard_indices(self, frame: T, id_col: str, mode: str, n: int) -> list[np.ndarray]:
        """Partition row positions into `n` shards."""
        ...

    def take(self, frame: T, indices: np.ndarray) -> T:
        """Select rows by label, as produced by ``shard_mode="index"``."""
        ...

    def take_positional(self, frame: T, indices: np.ndarray) -> T:
        """Select rows by position, as produced by ``shard_mode="id"``.

        Identical to :meth:`take` for frame types with no separate row labels.
        """
        ...

    def concat(self, parts: list[T]) -> T:
        """Combine shard outputs back into one frame."""
        ...

    async def run_shard(
        self, job_factory: Callable[[], Any], frame: T, store_uri: str | None, spec: ShardSpec
    ) -> T:
        """Execute one shard and return its outputs."""
        ...

    def empty_with_id(self, id_col: str) -> T:
        """Return an empty frame carrying only `id_col`, for resume bootstrapping."""
        ...

    @property
    def store_factory(self) -> Callable[[str], CheckpointStore]:
        """The checkpoint store class this frame type reads and writes."""
        ...


__all__ = ["FrameOps", "ShardSpec"]
