# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from domyn_swarm.checkpoint.store import InMemoryStore, ParquetShardStore


@dataclass(frozen=True)
class CheckpointLayout:
    """Where a job's checkpoint state lives and how it is split across shards.

    Attributes:
        checkpointing: Whether checkpoint state is read and written.
        store_uri: Base checkpoint store URI. Required when `checkpointing` is set.

    Raises:
        ValueError: On construction, if checkpointing is enabled without a store URI.
    """

    checkpointing: bool
    store_uri: str | None

    def __post_init__(self) -> None:
        if self.checkpointing and self.store_uri is None:
            raise ValueError("store_uri is required when checkpointing is enabled.")

    def store(self) -> InMemoryStore | ParquetShardStore:
        """Build the checkpoint store for an unsharded run."""
        if self.store_uri is not None and self.checkpointing:
            return ParquetShardStore(self.store_uri)
        return InMemoryStore()

    def require_sharded(self) -> str:
        """Return the base store URI, which sharded execution requires.

        Raises:
            ValueError: If checkpointing is disabled.
        """
        if not self.checkpointing:
            raise ValueError("Sharded execution requires checkpointing to be enabled.")
        assert self.store_uri is not None
        return self.store_uri

    def shard_uri(self, shard_id: int) -> str:
        """Return the store URI for a zero-based shard index.

        Raises:
            ValueError: If the layout has no store URI.
        """
        if self.store_uri is None:
            raise ValueError("store_uri is required when running sharded jobs.")
        return self.store_uri.replace(".parquet", f"_shard{shard_id}.parquet")

    def done_ids(
        self,
        *,
        id_col: str,
        nshards: int,
        store_factory: Callable[[str], Any],
        empty_data_factory: Callable[[], Any],
    ) -> set[Any]:
        """Collect done ids across all shard checkpoint stores.

        Args:
            id_col: Column name for row ids.
            nshards: Number of shards to scan.
            store_factory: Returns a checkpoint store for a shard URI.
            empty_data_factory: Returns an empty dataset for `store.prepare()`.
        """
        done: set[Any] = set()
        for shard_id in range(nshards):
            store = store_factory(self.shard_uri(shard_id))
            _ = store.prepare(empty_data_factory(), id_col)
            done.update(getattr(store, "done_ids", set()))
        return done
