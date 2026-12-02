# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Iterable
import glob
import math
import os
from pathlib import Path

import pandas as pd
import pyarrow as pa

from domyn_swarm.data.backends.base import DataBackend, JobBatch
from domyn_swarm.data.backends.patterns import expand_brace_ranges


class PandasBackend(DataBackend):
    name = "pandas"

    def read(self, path: Path, *, limit: int | None = None, **kwargs) -> pd.DataFrame:
        def _read_single(file_path: Path, suffix: str) -> pd.DataFrame:
            match suffix:
                case ".parquet":
                    return pd.read_parquet(file_path, **kwargs)
                case ".csv":
                    return pd.read_csv(file_path, **kwargs)
                case ".jsonl":
                    opts = {"orient": "records", "lines": True, **kwargs}
                    return pd.read_json(file_path, **opts)
                case _:
                    raise ValueError(f"Unsupported file format: {suffix}")

        path = Path(path)

        path_str = str(path)
        patterns = expand_brace_ranges(path_str)

        if path.is_dir():
            # Pandas supports reading a directory of parquet files directly.
            df = pd.read_parquet(path_str, **kwargs)
            return df.head(limit) if limit else df

        matched: list[str] = []
        for pat in patterns:
            has_wildcard = any(ch in pat for ch in ("*", "?", "["))
            if has_wildcard:
                matched.extend(glob.glob(pat))
            else:
                matched.append(pat)

        if len(patterns) > 1 or any(any(ch in pat for ch in ("*", "?", "[")) for pat in patterns):
            matched = sorted(dict.fromkeys(matched))
            if not matched:
                raise ValueError(f"No files matched pattern: {path}")
            suffixes = {Path(p).suffix.lower() for p in matched}
            if suffixes != {".parquet"}:
                raise ValueError(f"Unsupported file format for glob pattern: {suffixes}")
            df = pd.concat((_read_single(Path(p), ".parquet") for p in matched), ignore_index=True)
            return df.head(limit) if limit else df

        df = _read_single(path, path.suffix.lower())

        return df.head(limit) if limit else df

    def write(
        self, data: pd.DataFrame, path: Path, *, nshards: int | None = None, **kwargs
    ) -> None:
        path = Path(path)
        is_dir_target = path.is_dir()
        has_suffix = path.suffix != ""
        is_dir_output = is_dir_target or not has_suffix

        if is_dir_output:
            # Allow parquet datasets to be written to a directory (or suffix-less path).
            dest_dir = path
            os.makedirs(dest_dir, exist_ok=True)
            target = dest_dir
            suffix = ".parquet"
        else:
            os.makedirs(path.parent, exist_ok=True)
            target = path
            suffix = path.suffix.lower()

        match suffix:
            case ".parquet":
                if is_dir_output:
                    _save_parquet_shards(data, target, nshards, kwargs)
                else:
                    data.to_parquet(target, index=False, **kwargs)
            case ".csv":
                data.to_csv(target, index=False, **kwargs)
            case ".jsonl":
                opts = {"orient": "records", "lines": True, **kwargs}
                data.to_json(target, **opts)
            case _:
                raise ValueError(f"Unsupported output file format: {suffix}")

    def schema(self, data: pd.DataFrame) -> dict[str, str]:
        return {str(k): str(v) for k, v in data.dtypes.items()}

    def to_pandas(self, data: pd.DataFrame) -> pd.DataFrame:
        return data

    def from_pandas(self, df: pd.DataFrame) -> pd.DataFrame:
        return df

    def to_arrow(self, data: pd.DataFrame) -> pa.Table:
        """Convert a pandas DataFrame to an Arrow table."""
        return pa.Table.from_pandas(data, preserve_index=False)

    def from_arrow(self, table: pa.Table) -> pd.DataFrame:
        """Convert an Arrow table to a pandas DataFrame."""
        return table.to_pandas(ignore_metadata=True)

    def slice(self, data: pd.DataFrame, indices: list[int]) -> pd.DataFrame:
        return data.iloc[indices]

    def iter_batches(self, data: pd.DataFrame, *, batch_size: int) -> Iterable[pd.DataFrame]:
        for start in range(0, len(data), batch_size):
            yield data.iloc[start : start + batch_size]

    def iter_job_batches(
        self, data: pd.DataFrame, *, batch_size: int, id_col: str, input_col: str
    ) -> Iterable[JobBatch]:
        """Yield normalized batches for SwarmJob execution.

        Args:
            data: Input pandas DataFrame.
            batch_size: Maximum number of rows per yielded batch.
            id_col: Column containing stable ids.
            input_col: Column containing job input values.

        Yields:
            `JobBatch` objects containing ids, items, and the batch DataFrame.
        """
        for batch in self.iter_batches(data, batch_size=batch_size):
            yield JobBatch(
                ids=batch[id_col].to_list(),
                items=batch[input_col].to_list(),
                batch=batch,
            )


def _coerce_nshards(df: pd.DataFrame, nshards: int | None) -> int:
    if nshards is None:
        nshards = df.attrs.get("nshards")
    if nshards is None:
        nshards = df.attrs.get("n_shards")
    if nshards is None:
        return 1
    try:
        return max(1, int(nshards))
    except (TypeError, ValueError):
        return 1


def _shard_filename(shard_id: int, nshards: int) -> str:
    width = max(1, len(str(nshards - 1)))
    return f"data-{shard_id:0{width}d}.parquet"


def _save_parquet_shards(
    df: pd.DataFrame, dest_dir: Path, nshards: int | None, write_kwargs: dict
) -> None:
    resolved = _coerce_nshards(df, nshards)
    total_rows = len(df)
    if total_rows == 0:
        df.to_parquet(dest_dir / _shard_filename(0, resolved), index=False, **write_kwargs)
        return
    if resolved == 1:
        df.to_parquet(dest_dir / "data.parquet", index=False, **write_kwargs)
        return
    chunk_size = math.ceil(total_rows / resolved)
    for shard_id in range(resolved):
        start = shard_id * chunk_size
        if start >= total_rows:
            break
        end = min(start + chunk_size, total_rows)
        df.iloc[start:end].to_parquet(
            dest_dir / _shard_filename(shard_id, resolved),
            index=False,
            **write_kwargs,
        )
