# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from dataclasses import dataclass
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pandas as pd
import pyarrow as pa

from domyn_swarm.checkpoint.arrow_store import ArrowShardStore, InMemoryArrowStore
from domyn_swarm.checkpoint.store import FlushBatch
from domyn_swarm.data.backends.base import DataBackend
from domyn_swarm.jobs.api.base import OutputJoinMode, SwarmJob
from domyn_swarm.jobs.api.runner import normalize_batch_outputs
from domyn_swarm.jobs.execution.arrow import _join_arrow_outputs, _merge_shard_outputs
from domyn_swarm.jobs.io.checkpointing import CheckpointLayout
from domyn_swarm.jobs.io.columns import require_id_column
from domyn_swarm.jobs.io.sharding import shard_indices_by_id, shard_output_filename

if TYPE_CHECKING:
    import polars as pl


@dataclass
class PolarsRunnerConfig:
    """Configuration for PolarsJobRunner."""

    id_col: str = "_row_id"
    checkpoint_every: int = 16
    batch_size: int | None = None


class PolarsJobRunner:
    """Polars-native runner that processes inputs via backend `iter_batches`.

    This runner avoids pandas conversions by:
    - keeping the input dataset as a polars DataFrame/LazyFrame
    - iterating polars DataFrame batches via `DataBackend.iter_batches`
    - checkpointing outputs via `ArrowShardStore` (parquet shards)

    Notes:
        For LazyFrame inputs (e.g. created via `polars.scan_parquet`), batching is driven by the
        backend's `iter_batches`, which may execute the query in streaming mode and yield
        materialized DataFrame batches. The final output join still requires a full scan/collect.
    """

    def __init__(
        self,
        store: ArrowShardStore | InMemoryArrowStore,
        backend: DataBackend,
        cfg: PolarsRunnerConfig | None = None,
    ):
        """Initialize the runner with a checkpoint store and a backend.

        Args:
            store: Checkpoint store used for resume and flushes.
            backend: Data backend providing `iter_batches`.
            cfg: Optional configuration for id column and batch sizing.
        """
        self.store = store
        self.backend = backend
        self.cfg = cfg or PolarsRunnerConfig()

    def _column_names(self, data: pl.DataFrame | pl.LazyFrame) -> list[str]:
        """Return column names without forcing an expensive schema resolution.

        Args:
            data: Polars DataFrame or LazyFrame.

        Returns:
            List of column names.
        """
        import polars as pl

        if isinstance(data, pl.LazyFrame):
            return data.collect_schema().names()
        return list(data.columns)

    def _ensure_id(self, data: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
        """Ensure `id_col` exists on the dataset, injecting it if needed.

        Args:
            data: Polars DataFrame or LazyFrame.

        Returns:
            Data with an `id_col` column.
        """
        if self.cfg.id_col in self._column_names(data):
            return data
        return data.with_row_index(self.cfg.id_col)

    def _scan_checkpoint_outputs(self) -> pl.LazyFrame | None:
        """Build a LazyFrame over checkpoint outputs if available.

        Returns:
            LazyFrame over checkpoint outputs, or None when no outputs exist.
        """
        import polars as pl

        store = self.store
        if not isinstance(store, ArrowShardStore):
            return None

        unstrip = getattr(store.fs, "unstrip_protocol", None)

        def _with_protocol(path: str) -> str:
            if callable(unstrip):
                return cast(str, unstrip(path))
            return path

        parts = sorted(store.fs.glob(store.dir_path + "*.parquet"))
        if parts:
            part_paths = [_with_protocol(p) for p in parts]
            return pl.scan_parquet(part_paths)
        if store.fs.exists(store.base_path):
            return pl.scan_parquet(_with_protocol(store.base_path))
        return None

    def _stream_output_to_path(
        self,
        *,
        data: pl.DataFrame | pl.LazyFrame,
        input_col: str,
        mode: OutputJoinMode,
        output_file: Path,
    ) -> bool:
        """Stream output directly to a parquet file when possible.

        Args:
            data: Input data (DataFrame or LazyFrame).
            input_col: Input column name.
            mode: Output join mode.
            output_file: Parquet file path to stream outputs into.

        Returns:
            True if output was streamed to the file, False otherwise.
        """
        import polars as pl

        out_lf = self._scan_checkpoint_outputs()
        if out_lf is None:
            return False

        output_file.parent.mkdir(parents=True, exist_ok=True)
        if mode == OutputJoinMode.REPLACE:
            out_lf.sink_parquet(output_file)
            return True

        output_columns = [c for c in out_lf.collect_schema().names() if c != self.cfg.id_col]
        base, collisions = self._resolve_join_base(
            data,
            input_col=input_col,
            mode=mode,
            output_columns=output_columns,
        )

        base_lf = base.lazy() if isinstance(base, pl.DataFrame) else base

        base_lf, out_lf = self._apply_collision_suffixes_lazy(base_lf, out_lf, collisions)
        base_lf.join(
            out_lf,
            on=self.cfg.id_col,
            how="left",
            maintain_order="left",
        ).sink_parquet(output_file)
        return True

    def _resolve_mode(
        self,
        job: SwarmJob,
        output_mode: OutputJoinMode | None,
    ) -> OutputJoinMode:
        """Resolve the output mode for a run.

        Args:
            job: SwarmJob instance providing defaults.
            output_mode: Optional output mode override.

        Returns:
            Resolved OutputJoinMode.
        """
        mode = output_mode or getattr(job, "output_mode", OutputJoinMode.APPEND)
        return OutputJoinMode(mode) if isinstance(mode, str) else mode

    def _apply_collision_suffixes_lazy(
        self,
        base: pl.LazyFrame,
        outputs: pl.LazyFrame,
        collisions: set[str],
    ) -> tuple[pl.LazyFrame, pl.LazyFrame]:
        """Apply pandas-like suffixes for colliding columns on LazyFrames."""
        if not collisions:
            return base, outputs
        base = base.rename({c: f"{c}_x" for c in collisions})
        outputs = outputs.rename({c: f"{c}_y" for c in collisions})
        return base, outputs

    def _apply_collision_suffixes_df(
        self,
        base: pl.DataFrame,
        outputs: pl.DataFrame,
        collisions: set[str],
    ) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Apply pandas-like suffixes for colliding columns on DataFrames."""
        if not collisions:
            return base, outputs
        base = base.rename({c: f"{c}_x" for c in collisions})
        outputs = outputs.rename({c: f"{c}_y" for c in collisions})
        return base, outputs

    def _resolve_join_base(
        self,
        data: pl.DataFrame | pl.LazyFrame,
        *,
        input_col: str,
        mode: OutputJoinMode,
        output_columns: list[str],
    ) -> tuple[pl.DataFrame | pl.LazyFrame, set[str]]:
        """Build the base frame for output joins and detect name collisions.

        Args:
            data: Polars DataFrame or LazyFrame.
            input_col: Column name to read inputs from.
            mode: Output join mode (APPEND or IO_ONLY).
            output_columns: Output column names (excluding id column).

        Returns:
            Tuple of (base frame, colliding column names).
        """
        all_columns = self._column_names(data)
        if mode == OutputJoinMode.IO_ONLY:
            base_columns = [self.cfg.id_col, input_col]
            extra = [c for c in all_columns if c not in base_columns and c in output_columns]
            base_columns.extend(extra)
            base = data.select(base_columns)
        else:
            base_columns = all_columns
            base = data
        collisions = set(base_columns) & set(output_columns)
        return base, collisions

    def _ensure_input_col(self, data: pl.DataFrame | pl.LazyFrame, input_col: str) -> None:
        """Validate that the input column exists when eager data is used.

        Args:
            data: Polars DataFrame or LazyFrame.
            input_col: Column name to read inputs from.

        Raises:
            ValueError: If the input column is missing on eager data.
        """
        import polars as pl

        if not isinstance(data, pl.LazyFrame) and input_col not in self._column_names(data):
            raise ValueError(f"input_col '{input_col}' not found in dataset")

    def _prepare_done_ids(self) -> set[Any]:
        """Populate checkpoint store state and return known done ids.

        Returns:
            Set of ids already processed.
        """
        empty = pa.Table.from_pydict({self.cfg.id_col: []})
        _ = self.store.prepare(empty, self.cfg.id_col)
        return set(getattr(self.store, "done_ids", set()))

    def _resolve_batch_size(self, job: SwarmJob) -> int:
        """Resolve the batch size for iterating job batches.

        Args:
            job: SwarmJob instance providing defaults.

        Returns:
            Batch size to use.
        """
        return int(
            self.cfg.batch_size
            or getattr(job, "native_batch_size", None)
            or self.cfg.checkpoint_every
        )

    def _iter_todo_batches(
        self,
        data: pl.DataFrame | pl.LazyFrame,
        *,
        input_col: str,
        done_ids: set[Any],
        batch_size: int,
    ) -> Iterator[tuple[pl.DataFrame, list[Any], list[Any]]]:
        """Iterate batches that still need processing.

        Args:
            data: Polars DataFrame or LazyFrame.
            input_col: Column name to read inputs from.
            done_ids: Set of ids already processed.
            batch_size: Batch size for iteration.

        Yields:
            Tuples of (batch, todo_ids, todo_items).
        """
        import polars as pl

        for job_batch in self.backend.iter_job_batches(
            data,
            batch_size=batch_size,
            id_col=self.cfg.id_col,
            input_col=input_col,
        ):
            batch = job_batch.batch
            if not isinstance(batch, pl.DataFrame):
                raise ValueError("Polars runner expects job batches to carry polars.DataFrame")

            ids = job_batch.ids
            items = job_batch.items

            todo_indices = [i for i, item_id in enumerate(ids) if item_id not in done_ids]
            if not todo_indices:
                continue

            todo_ids = [ids[i] for i in todo_indices]
            todo_items = [items[i] for i in todo_indices]
            todo_df = batch if len(todo_indices) == batch.height else batch[todo_indices]
            yield todo_df, todo_ids, todo_items

    def _build_flush_cb(
        self,
        todo_ids: list[Any],
        output_cols: list[str] | None,
        done_ids: set[Any],
    ):
        """Build a flush callback that writes outputs and updates done ids.

        Args:
            todo_ids: IDs for the current batch of work.
            output_cols: Output column names (None for dict outputs).
            done_ids: Mutable set of processed ids.

        Returns:
            Async callback suitable for SwarmJob.transform_streaming.
        """

        async def _on_flush(local_indices: list[int], local_outputs: list[Any]) -> None:
            flush_ids = [todo_ids[i] for i in local_indices]
            rows, cols = normalize_batch_outputs(local_outputs, output_cols)
            await self.store.flush(
                FlushBatch(ids=flush_ids, rows=rows),
                output_cols=cols,
            )
            done_ids.update(flush_ids)

        return _on_flush

    def _align_id_dtype(
        self, data: pl.DataFrame | pl.LazyFrame, out_df: pl.DataFrame
    ) -> pl.DataFrame:
        """Cast `out_df`'s id column to match the input's id column dtype.

        A shard assigned zero rows (e.g. an unlucky id-hash bucket) never flushes
        anything, so `ArrowShardStore.finalize()` returns a table built from an
        empty Python list for the id column. Arrow (and polars, converting from
        it) can only type that column `Null`, since there is nothing to infer a
        real dtype from. Joining that against the input's correctly-typed id
        column in `_finalize_output` would otherwise raise
        `SchemaError: datatypes of join keys don't match`.

        Args:
            data: Input polars DataFrame or LazyFrame (already has the id column).
            out_df: Output DataFrame built from the checkpoint store's `finalize()`.

        Returns:
            `out_df` with its id column cast to the input's id column dtype when
            they differ; unchanged otherwise.
        """
        import polars as pl

        if self.cfg.id_col not in out_df.columns:
            return out_df
        schema = data.collect_schema() if isinstance(data, pl.LazyFrame) else data.schema
        expected = schema.get(self.cfg.id_col)
        if expected is not None and out_df.schema[self.cfg.id_col] != expected:
            out_df = out_df.with_columns(pl.col(self.cfg.id_col).cast(expected))
        return out_df

    def _finalize_output(
        self,
        data: pl.DataFrame | pl.LazyFrame,
        *,
        out_df: pl.DataFrame,
        mode: OutputJoinMode,
        input_col: str,
    ) -> pl.DataFrame:
        """Finalize and join outputs for a run.

        Args:
            data: Polars DataFrame or LazyFrame.
            out_df: Output DataFrame built from checkpoint store.
            mode: Output join mode.
            input_col: Input column name.

        Returns:
            Final Polars DataFrame with outputs joined.
        """
        import polars as pl

        if mode == OutputJoinMode.REPLACE:
            return out_df

        output_columns = [c for c in out_df.columns if c != self.cfg.id_col]
        base, collisions = self._resolve_join_base(
            data,
            input_col=input_col,
            mode=mode,
            output_columns=output_columns,
        )
        if isinstance(base, pl.LazyFrame):
            base, out_lf = self._apply_collision_suffixes_lazy(base, out_df.lazy(), collisions)
            return base.join(
                out_lf, on=self.cfg.id_col, how="left", maintain_order="left"
            ).collect()
        base_df, out_df = self._apply_collision_suffixes_df(base, out_df, collisions)
        return base_df.join(out_df, on=self.cfg.id_col, how="left", maintain_order="left")

    async def run(
        self,
        job: SwarmJob,
        data: pl.DataFrame | pl.LazyFrame,
        *,
        input_col: str,
        output_cols: list[str] | None,
        output_mode: OutputJoinMode | None = None,
        output_path: Path | None = None,
        shard_output: bool = False,
    ) -> pl.DataFrame | None:
        """Run a SwarmJob against a polars DataFrame/LazyFrame using batch iteration.

        Args:
            job: SwarmJob instance to execute.
            data: Input polars DataFrame or LazyFrame.
            input_col: Column name to read inputs from.
            output_cols: Output column names (None for dict outputs).
            output_mode: Output join mode (APPEND, REPLACE, IO_ONLY).
            output_path: Optional output path. For directory outputs, passing a directory enables
                streaming to a single parquet file inside that directory. When `shard_output` is
                True, `output_path` must be a parquet file path and the output will be written
                using checkpoint outputs as the source of truth.
            shard_output: If True, write a single shard parquet file from checkpoint outputs
                into `output_path` (file).

        Returns:
            Polars DataFrame with job outputs (and inputs depending on mode), or None if
            the output is written directly to a directory.
        """
        import polars as pl

        self._ensure_input_col(data, input_col)

        mode = self._resolve_mode(job, output_mode)
        data = self._ensure_id(data)

        done_ids = self._prepare_done_ids()

        batch_size = self._resolve_batch_size(job)

        for _todo_df, todo_ids, todo_items in self._iter_todo_batches(
            data,
            input_col=input_col,
            done_ids=done_ids,
            batch_size=batch_size,
        ):
            on_flush = self._build_flush_cb(todo_ids, output_cols, done_ids)
            await job.transform_streaming(
                todo_items,
                on_flush=on_flush,
                checkpoint_every=self.cfg.checkpoint_every,
            )

        if isinstance(self.store, ArrowShardStore):
            if shard_output:
                if output_path is None or output_path.suffix == "":
                    raise ValueError("shard_output requires output_path to be a parquet file.")
                if self._stream_output_to_path(
                    data=data,
                    input_col=input_col,
                    mode=mode,
                    output_file=output_path,
                ):
                    return None

            if output_path is not None and (output_path.is_dir() or output_path.suffix == ""):
                target = output_path / "data-000000.parquet"
                if self._stream_output_to_path(
                    data=data,
                    input_col=input_col,
                    mode=mode,
                    output_file=target,
                ):
                    return None

        out_table = await asyncio.to_thread(self.store.finalize)
        out_df = cast(pl.DataFrame, pl.from_arrow(out_table))
        out_df = self._align_id_dtype(data, out_df)
        return self._finalize_output(
            data,
            out_df=out_df,
            mode=mode,
            input_col=input_col,
        )


async def run_polars_job(
    job_factory: Any,
    backend: DataBackend,
    data: Any,
    *,
    input_col: str,
    output_cols: list[str] | None,
    store_uri: str | None,
    checkpoint_every: int,
    checkpointing: bool,
    id_col: str,
    output_path: Path | None = None,
    shard_output: bool = False,
) -> Any:
    """Run a job using the polars runner with Arrow-based checkpointing.

    Args:
        job_factory: Callable returning a SwarmJob instance.
        backend: Data backend (must yield polars batches for iter_batches).
        data: Input data (polars DataFrame or LazyFrame).
        input_col: Input column name.
        output_cols: Output column names (None for dict outputs).
        store_uri: Base checkpoint store URI (required if checkpointing).
        checkpoint_every: Flush interval in items.
        checkpointing: Whether to read/write checkpoint state.
        id_col: Column name used for stable row ids.
        output_path: Optional output path. When `shard_output` is True, this must be a
            parquet file path to write the shard output into.
        shard_output: If True, write a single shard parquet output using checkpoint outputs
            as the source of truth.

    Returns:
        Backend-native output (polars DataFrame) or None when outputs are written directly
        to a parquet file (shard output) or streamed to a directory target.
    """
    CheckpointLayout(checkpointing, store_uri)
    if shard_output and not checkpointing:
        raise ValueError("shard_output requires checkpointing to be enabled.")

    try:
        import polars as pl  # noqa: F401
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("Polars runner requires `polars` to be installed.") from exc

    store = ArrowShardStore(store_uri) if checkpointing and store_uri else InMemoryArrowStore()
    cfg = PolarsRunnerConfig(id_col=id_col, checkpoint_every=checkpoint_every)
    runner = PolarsJobRunner(store, backend, cfg)
    job = job_factory()
    return await runner.run(
        job,
        data,
        input_col=input_col,
        output_cols=output_cols,
        output_mode=getattr(job, "output_mode", OutputJoinMode.APPEND),
        output_path=output_path,
        shard_output=shard_output,
    )


def _coerce_polars_data(data: Any, *, id_col: str) -> Any:
    """Convert supported inputs into a polars DataFrame or LazyFrame.

    Args:
        data: Input dataset-like object.
        id_col: Column name used for stable row ids.

    Returns:
        Polars DataFrame or LazyFrame.

    Raises:
        ValueError: If the input cannot be converted to polars.
    """
    import polars as pl

    if isinstance(data, pd.DataFrame):
        df = data
        if id_col not in df.columns:
            df = df.copy(deep=False)
            df[id_col] = df.index
        data = pl.from_pandas(df)
    elif isinstance(data, pa.Table):
        data = pl.from_arrow(data)

    if not isinstance(data, pl.DataFrame | pl.LazyFrame):
        raise ValueError("Polars runner expects a polars DataFrame or LazyFrame.")
    return data


def _validate_polars_inputs(
    data: Any,
    *,
    require_id: bool,
    id_col: str,
    checkpointing: bool,
    store_uri: str | None,
) -> None:
    """Validate polars execution preconditions.

    Args:
        data: Polars DataFrame or LazyFrame.
        require_id: Whether id_col must already exist in the input.
        id_col: Column name used for stable row ids.
        checkpointing: Whether checkpointing is enabled.
        store_uri: Store URI for checkpointing.

    Raises:
        ValueError: If required preconditions are not met.
    """
    if require_id:
        import polars as pl

        if isinstance(data, pl.LazyFrame):
            if id_col not in data.collect_schema().names():
                raise ValueError(f"Missing required id column: {id_col}")
        else:
            require_id_column(data, id_col)
    CheckpointLayout(checkpointing, store_uri)


def _ensure_polars_id(data: Any, id_col: str) -> Any:
    """Ensure the id column exists on a polars frame.

    Args:
        data: Polars DataFrame or LazyFrame.
        id_col: Column name used for stable row ids.

    Returns:
        Polars DataFrame or LazyFrame with id_col present.
    """
    import polars as pl

    names = data.collect_schema().names() if isinstance(data, pl.LazyFrame) else list(data.columns)
    if id_col not in names:
        return data.with_row_index(id_col)
    return data


def _collect_polars_data(data: Any) -> Any:
    """Collect a polars LazyFrame into a DataFrame.

    Args:
        data: Polars DataFrame or LazyFrame.

    Returns:
        Polars DataFrame.
    """
    import polars as pl

    if isinstance(data, pl.LazyFrame):
        return data.collect()
    return data


async def _run_polars(
    *,
    job_factory: Callable[[], Any],
    backend: DataBackend,
    data: Any,
    input_col: str,
    output_cols: list[str] | None,
    id_col: str,
    require_id: bool,
    nshards: int,
    shard_mode: str,
    global_resume: bool,
    store_uri: str | None,
    checkpoint_every: int,
    checkpointing: bool,
    output_path: Path | None,
    shard_output: bool,
) -> Any:
    """Run the polars execution path for non-ray backends.

    Args:
        job_factory: Callable producing a SwarmJob instance.
        backend: Data backend used for conversion.
        data: Polars DataFrame or LazyFrame.
        input_col: Input column name in the dataset.
        output_cols: Output columns to produce (None for dict outputs).
        id_col: Column name used for stable row ids.
        require_id: Whether id_col must already exist in the input.
        nshards: Number of shards to split the input into.
        shard_mode: Sharding strategy ("id" for stable id hashing, "index" for legacy order).
        global_resume: Whether to resume using global done ids across shards. Ignored
            when `shard_output` is True; see the comment on the filter below.
        store_uri: Base checkpoint store URI.
        checkpoint_every: Flush interval in items.
        checkpointing: Whether checkpointing is enabled.
        output_path: Optional output path for direct shard writes.

    Returns:
        Polars DataFrame containing job outputs, or None when outputs are written directly
        to a directory.
    """
    data = _coerce_polars_data(data, id_col=id_col)
    _validate_polars_inputs(
        data,
        require_id=require_id,
        id_col=id_col,
        checkpointing=checkpointing,
        store_uri=store_uri,
    )

    if nshards <= 1:
        if not require_id:
            data = _ensure_polars_id(data, id_col)
        if (
            shard_output
            and output_path is not None
            and (output_path.is_dir() or output_path.suffix == "")
        ):
            output_path = output_path / shard_output_filename(0, 1)
        return await _run_polars_single(
            job_factory=job_factory,
            backend=backend,
            data=data,
            input_col=input_col,
            output_cols=output_cols,
            store_uri=store_uri,
            checkpoint_every=checkpoint_every,
            checkpointing=checkpointing,
            id_col=id_col,
            output_path=output_path,
            shard_output=shard_output,
        )

    if shard_output:
        is_dir_output = output_path is not None and (
            output_path.is_dir() or output_path.suffix == ""
        )
        if not is_dir_output:
            raise ValueError(
                "shard_output requires output_path to be a directory when running with nshards>1."
            )

    layout = CheckpointLayout(checkpointing, store_uri)
    layout.require_sharded()
    if shard_mode not in {"id", "index"}:
        raise ValueError(f"Unsupported shard_mode: {shard_mode}")
    data = _ensure_polars_id(data, id_col)
    data = _collect_polars_data(data)
    data_full = data

    # The global-resume filter is deliberately skipped when `shard_output` is on.
    # Each shard streams its own parquet file by left-joining that shard's
    # checkpoint outputs onto the shard's slice of `data`
    # (`PolarsJobRunner._stream_output_to_path`), so a row filtered out of `data`
    # here is absent from the join's left side and therefore missing from the
    # file that overwrites the previous run's -- silently dropping rows that were
    # already complete. Unlike the non-sharded path there is no
    # `_finalize_polars_global_resume` pass afterwards to reconcile them, because
    # `shard_output` returns early by design: streaming per shard is the whole
    # reason to use it, and rebuilding one merged frame would defeat that.
    #
    # Resume is still correct without the filter: each shard's own checkpoint
    # store already skips ids that shard finished, and `shard_mode="id"` hashes an
    # id to a stable shard, so per-shard resume equals global resume whenever
    # `nshards` is unchanged -- already required, since `nshards` is part of the
    # checkpoint layout. They diverge only when `nshards` changed, where a moved
    # id is reprocessed in its new shard rather than dropped from the output.
    if global_resume and checkpointing and not shard_output:
        done_ids = layout.done_ids(
            id_col=id_col,
            nshards=nshards,
            store_factory=ArrowShardStore,
            empty_data_factory=lambda: pa.Table.from_pydict({id_col: []}),
        )
        if done_ids:
            import polars as pl

            data = data.filter(~pl.col(id_col).is_in(list(done_ids)))
    parts = await _run_polars_sharded(
        job_factory=job_factory,
        backend=backend,
        data=data,
        input_col=input_col,
        output_cols=output_cols,
        store_uri=store_uri,
        checkpoint_every=checkpoint_every,
        checkpointing=checkpointing,
        id_col=id_col,
        nshards=nshards,
        output_path=output_path,
        shard_output=shard_output,
        shard_mode=shard_mode,
    )
    if shard_output or not (global_resume and checkpointing):
        return parts
    output_mode = getattr(job_factory(), "output_mode", OutputJoinMode.APPEND)
    return _finalize_polars_global_resume(
        data_full=data_full,
        store_uri=store_uri,
        nshards=nshards,
        id_col=id_col,
        input_col=input_col,
        output_mode=output_mode,
        backend=backend,
    )


def _finalize_polars_global_resume(
    *,
    data_full: pl.DataFrame,
    store_uri: str | None,
    nshards: int,
    id_col: str,
    input_col: str,
    output_mode: OutputJoinMode | str,
    backend: DataBackend,
) -> Any:
    """Rebuild outputs from all shards and join against the full polars input.

    Args:
        data_full: Original polars DataFrame before filtering.
        store_uri: Checkpoint store URI.
        nshards: Number of shards.
        id_col: Column name containing stable ids.
        input_col: Input column name.
        output_mode: Output join mode (APPEND, REPLACE, IO_ONLY).
        backend: Data backend used for conversions.

    Returns:
        Polars DataFrame with outputs merged against the full input.
    """
    if store_uri is None:
        raise ValueError("store_uri is required when global_resume is enabled.")
    merged = _merge_shard_outputs(store_uri=store_uri, nshards=nshards, id_col=id_col)
    base_table = backend.to_arrow(data_full)
    joined = _join_arrow_outputs(
        table=base_table,
        out_table=merged,
        input_col=input_col,
        output_mode=output_mode,
        id_col=id_col,
    )
    return backend.from_arrow(joined)


async def _run_polars_single(
    *,
    job_factory: Callable[[], Any],
    backend: DataBackend,
    data: Any,
    input_col: str,
    output_cols: list[str] | None,
    store_uri: str | None,
    checkpoint_every: int,
    checkpointing: bool,
    id_col: str,
    output_path: Path | None,
    shard_output: bool,
) -> Any:
    """Run a single-shard polars job.

    Args:
        job_factory: Callable producing a SwarmJob instance.
        backend: Data backend used for conversion.
        data: Polars DataFrame or LazyFrame.
        input_col: Input column name in the dataset.
        output_cols: Output columns to produce (None for dict outputs).
        store_uri: Base checkpoint store URI.
        checkpoint_every: Flush interval in items.
        checkpointing: Whether checkpointing is enabled.
        id_col: Column name used for stable row ids.
        output_path: Optional output path for direct shard writes.

    Returns:
        Polars DataFrame containing job outputs, or None when outputs are written directly
        to a directory.
    """
    return await run_polars_job(
        job_factory,
        backend,
        data,
        input_col=input_col,
        output_cols=output_cols,
        store_uri=store_uri,
        checkpoint_every=checkpoint_every,
        checkpointing=checkpointing,
        id_col=id_col,
        output_path=output_path,
        shard_output=shard_output,
    )


async def _run_polars_sharded(
    *,
    job_factory: Callable[[], Any],
    backend: DataBackend,
    data: Any,
    input_col: str,
    output_cols: list[str] | None,
    store_uri: str | None,
    checkpoint_every: int,
    checkpointing: bool,
    id_col: str,
    nshards: int,
    output_path: Path | None,
    shard_output: bool = False,
    shard_mode: str = "id",
) -> Any:
    """Run a sharded polars job with checkpointing.

    Args:
        job_factory: Callable producing a SwarmJob instance.
        backend: Data backend used for conversion.
        data: Polars DataFrame.
        input_col: Input column name in the dataset.
        output_cols: Output columns to produce (None for dict outputs).
        store_uri: Base checkpoint store URI.
        checkpoint_every: Flush interval in items.
        checkpointing: Whether checkpointing is enabled.
        id_col: Column name used for stable row ids.
        nshards: Number of shards to split the input into.
        output_path: Optional output directory.
        shard_output: If True, write one parquet output per shard into output_path using
            checkpoint outputs as the source of truth.
        shard_mode: Sharding strategy ("id" for stable id hashing, "index" for legacy order).

    Returns:
        Polars DataFrame containing job outputs, or None when outputs are written directly
        to per-shard parquet files.
    """
    import polars as pl

    total_rows = data.height
    if total_rows == 0:
        return await run_polars_job(
            job_factory,
            backend,
            data,
            input_col=input_col,
            output_cols=output_cols,
            store_uri=store_uri,
            checkpoint_every=checkpoint_every,
            checkpointing=checkpointing,
            id_col=id_col,
            output_path=None,
            shard_output=False,
        )

    if shard_mode not in {"id", "index"}:
        raise ValueError(f"Unsupported shard_mode: {shard_mode}")

    if shard_mode == "index":
        chunk_size = math.ceil(total_rows / nshards)

        def _slice(start: int):
            return data.slice(start, chunk_size)

        shard_starts = [shard_id * chunk_size for shard_id in range(nshards)]
    else:
        ids = data.get_column(id_col).to_list()
        indices = shard_indices_by_id(ids, nshards)

        def _slice(start: int):
            idx = indices[start]
            if len(idx) == 0:
                return data.head(0)
            return data[idx.tolist()]

        shard_starts = list(range(len(indices)))

    async def _one(i: int, start: int):
        sub = _slice(start)
        su = CheckpointLayout(checkpointing, store_uri).shard_uri(i)
        out_file = None
        if shard_output:
            if output_path is None:
                raise ValueError("shard_output requires an output directory.")
            output_path.mkdir(parents=True, exist_ok=True)
            out_file = output_path / shard_output_filename(i, nshards)
        return await run_polars_job(
            job_factory,
            backend,
            sub,
            input_col=input_col,
            output_cols=output_cols,
            store_uri=su,
            checkpoint_every=checkpoint_every,
            checkpointing=checkpointing,
            id_col=id_col,
            output_path=out_file,
            shard_output=shard_output,
        )

    tasks = []
    for shard_id, start in enumerate(shard_starts):
        if shard_mode == "index" and start >= total_rows:
            break
        tasks.append(_one(shard_id, start))
    parts = await asyncio.gather(*tasks)
    if shard_output:
        return None
    # A shard assigned zero rows (e.g. an unlucky id-hash bucket) never flushes
    # anything, so its checkpoint store's finalize() has only the id column to
    # join back against the input -- the resulting per-shard frame is missing
    # the output column(s) entirely, unlike every non-empty shard's frame.
    # `pl.concat(..., how="vertical")` requires matching schemas and rejects
    # that width mismatch outright. Drop empty parts before concatenating
    # instead, mirroring the same fix already applied to the pandas engine's
    # equivalent concat; an empty shard contributes zero rows either way.
    non_empty_parts = [part for part in parts if part.height > 0]
    return pl.concat(non_empty_parts if non_empty_parts else parts, how="vertical")
