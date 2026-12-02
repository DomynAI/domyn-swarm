# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

# domyn_swarm/jobs/cli/run.py
from _hashlib import HASH
import argparse
import asyncio
import glob
import hashlib
import importlib
import json
import logging
import mmap
import os
from pathlib import Path
import sys

import pyarrow as pa
from ulid import ULID

from domyn_swarm import utils
from domyn_swarm.data import BackendError, get_backend
from domyn_swarm.data.backends.patterns import expand_brace_ranges
from domyn_swarm.helpers.logger import setup_logger
from domyn_swarm.jobs.api.base import SwarmJob
from domyn_swarm.jobs.execution.dispatch import run_job_unified

logger = setup_logger(__name__, level=logging.INFO)


def _hash_file(
    file_path: utils.EnvPath,
    hasher: HASH,
    *,
    block_size: int,
) -> HASH:
    """Update a hasher with a file's bytes.

    Args:
        file_path: File path to hash.
        hasher: Hashlib hasher instance.
        block_size: Chunk size used for 32-bit mmap fallbacks.

    Returns:
        Updated hasher.
    """
    file_size = file_path.stat().st_size
    with file_path.open("rb", buffering=0) as f:
        # On 64-bit Pythons (or “small” files) we can map the whole thing.
        if sys.maxsize > 2**32 or file_size < 2**31:
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                hasher.update(mm)  # zero-copy→kernel pages it in lazily
        else:
            # 32-bit fall-back: slide a window across the file.
            offset = 0
            while offset < file_size:
                length = min(block_size, file_size - offset)
                with mmap.mmap(f.fileno(), length, offset=offset, access=mmap.ACCESS_READ) as mm:
                    hasher.update(mm)
                offset += length
    return hasher


def _expand_input_files(path_str: str) -> tuple[list[utils.EnvPath], bool]:
    """Expand a path string into a list of input files.

    Supports:
    - Brace-range expansion: `{0001..0100}`
    - Wildcard globs: `*`, `?`, `[...]`
    - Directory inputs: expands to all files under the directory

    Args:
        path_str: Input string.

    Returns:
        Tuple of (`files`, `pattern_mode`).
        `pattern_mode` is True when brace/glob expansion was used.
    """
    patterns = expand_brace_ranges(path_str)
    expanded = patterns != [path_str]
    has_wildcard = any(any(ch in pat for ch in ("*", "?", "[")) for pat in patterns)
    pattern_mode = expanded or has_wildcard

    if not pattern_mode:
        p = utils.EnvPath(path_str)
        if p.is_dir():
            return sorted(fp for fp in p.rglob("*") if fp.is_file()), True
        return [p], False

    matched: list[str] = []
    for pat in patterns:
        if any(ch in pat for ch in ("*", "?", "[")):
            matched.extend(glob.glob(pat))
        else:
            matched.append(pat)

    files: list[utils.EnvPath] = []
    for m in matched:
        p = utils.EnvPath(m)
        if p.is_dir():
            files.extend(sorted(fp for fp in p.rglob("*") if fp.is_file()))
        elif p.is_file():
            files.append(p)

    # De-dupe deterministically.
    unique_by_str = {str(p): p for p in files}
    return list(unique_by_str.values()), True


def _hash_file_set(files: list[utils.EnvPath], hasher: HASH, *, block_size: int) -> HASH:
    """Hash a set of files deterministically.

    The hash includes each file's relative path (relative to the common base directory) plus
    file contents. This makes the digest stable across different filesystem iteration orders.

    Args:
        files: File paths to hash.
        hasher: Hashlib hasher instance.
        block_size: Chunk size used for 32-bit mmap fallbacks.

    Returns:
        Updated hasher.
    """
    common = os.path.commonpath([str(p) for p in files])
    base_dir = utils.EnvPath(common)
    if base_dir.is_file():
        base_dir = utils.EnvPath(base_dir.parent)

    def _rel_key(p: utils.EnvPath) -> str:
        try:
            return p.relative_to(base_dir).as_posix()
        except Exception:
            return str(p)

    for p in sorted(files, key=_rel_key):
        rel = _rel_key(p)
        hasher.update(rel.encode("utf-8"))
        hasher = _hash_file(utils.EnvPath(p), hasher, block_size=block_size)
    return hasher


def _parquet_hash(
    path: Path | str,
    algorithm: str = "blake2b",
    *,
    block_size: int = 128 << 20,  # 128 MiB windows if we have to chunk
) -> str:
    """Return a cryptographic hash of Parquet inputs (file, directory, or patterns).

    Parameters
    ----------
    path : Path | str
        Location of the Parquet file, a directory (parquet dataset), or a pattern.
        Supported patterns:
        - Bash-like numeric brace ranges: `file-{0001..0100}.parquet`
        - Wildcard globs (pandas-style): `data-*.parquet`
    algorithm : str, default "blake2b"
        Any algo accepted by ``hashlib.new`` (e.g. "blake2b", "sha256", "md5").
        "blake2b" is built-in, very fast, and 64-bit wide; if you install the
        third-party `blake3` package you can pass ``algorithm="blake3"`` for
        even higher multi-core throughput.
    block_size : int, default 128 MiB
        Size of each memory-mapped window when we *must* chunk (mainly for
        32-bit Python).  Use a multiple of the OS page size for best results.

    Returns
    -------
    str
        Hexadecimal digest of the file contents.
    """
    env_path: utils.EnvPath = utils.EnvPath(path)
    h = hashlib.new(algorithm)
    if env_path.is_dir():
        files = sorted(utils.EnvPath(p) for p in env_path.rglob("*") if p.is_file())
        h = _hash_file_set(files, h, block_size=block_size)
        return h.hexdigest()[:8]

    files, pattern_mode = _expand_input_files(str(env_path))
    if pattern_mode:
        if not files:
            raise ValueError(f"No files matched pattern: {path}")
        if len(files) == 1:
            h = _hash_file(files[0], h, block_size=block_size)
            return h.hexdigest()[:8]
        h = _hash_file_set(files, h, block_size=block_size)
        return h.hexdigest()[:8]

    # Single concrete file path: preserve historic behavior (content-only).
    h = _hash_file(files[0], h, block_size=block_size)
    return h.hexdigest()[:8]


def _load_cls(path: str) -> type[SwarmJob]:
    mod, cls = path.split(":")
    return getattr(importlib.import_module(mod), cls)


def _write_result(
    backend,
    result,
    out_path: Path,
    nshards: int,
    backend_write_kwargs: dict,
    runner_choice: str,
):
    """Write a job result using the selected backend.

    Args:
        backend: Data backend used for writing.
        result: Job result in backend-native or Arrow form.
        out_path: Output path for the result.
        nshards: Number of shards to write (backend-dependent).
        backend_write_kwargs: Extra kwargs forwarded to backend write().
        runner_choice: Runner implementation name (pandas or arrow).
    """

    if runner_choice == "arrow" and isinstance(result, pa.Table):
        result = backend.from_arrow(result)

    backend.write(result, out_path, nshards=nshards, **backend_write_kwargs)


def parse_args(cli_args=None):
    if isinstance(cli_args, argparse.Namespace):
        return cli_args

    parser = argparse.ArgumentParser(description="Run a SwarmJob on a Parquet input.")

    parser.add_argument("--job-class", type=str, help="Job class path in format 'pkg.module:Class'")
    parser.add_argument("--model", type=str, help="Model name")
    parser.add_argument("--input-parquet", type=Path, help="Path to input Parquet file")
    parser.add_argument("--output-parquet", type=Path, help="Path to output Parquet file")
    parser.add_argument("--endpoint", type=str, help="Endpoint URL")
    parser.add_argument("--job-kwargs", type=str, default="{}", help="Extra JSON string kwargs")
    parser.add_argument(
        "--id-column",
        "--id-col",
        type=str,
        default=None,
        help="Optional column name used for stable row ids.",
    )
    parser.add_argument(
        "--num-shards",
        "--nthreads",
        dest="num_shards",
        type=int,
        default=1,
        help=(
            "How many shards to split the input into. This is part of the checkpoint "
            "layout: keep it fixed across resumes of the same job. `--nthreads` is a "
            "deprecated alias."
        ),
    )
    parser.add_argument(
        "--shard-mode",
        choices=["id", "index"],
        default="id",
        help="How to split input when --num-shards > 1. "
        "'id' uses stable id hashing (resume-friendly), "
        "'index' uses legacy row order sharding.",
    )
    parser.add_argument(
        "--global-resume",
        action="store_true",
        help="When resuming with sharded execution, filter inputs using global "
        "done ids across all shards (useful if --limit changed).",
    )
    parser.add_argument("--limit", default=None, type=int, required=False)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path(".checkpoints"),
        help="Directory to store checkpoint files",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=16,
        help="How often to checkpoint progress (in records)",
    )
    parser.add_argument(
        "--no-resume",
        "--ignore-checkpoints",
        action="store_true",
        help="Ignore existing checkpoints for this run (forces recompute).",
    )
    parser.add_argument(
        "--no-checkpointing",
        action="store_true",
        help="Disable checkpointing entirely (no read/write checkpoint state).",
    )
    parser.add_argument(
        "--runner",
        choices=["pandas", "arrow"],
        default="pandas",
        help="Deprecated; use --engine instead. Runner implementation to use for non-ray backends.",
    )
    parser.add_argument(
        "--engine",
        choices=["pandas", "arrow", "polars", "ray"],
        default=None,
        help="Execution engine to use. Takes precedence over the deprecated "
        "--runner/--data-backend pair.",
    )
    parser.add_argument(
        "--checkpoint-tag",
        type=str,
        default=None,
        help="An optional tag to be used when checkpointing is enabled. "
        "It will be used in place of the default hash-based tag.",
    )
    parser.add_argument(
        "--ray-address",
        type=str,
        default=None,
        help="Address of the Ray cluster to connect to run the SwarmJob (if using Ray backend).",
    )
    parser.add_argument(
        "--shard-output",
        action="store_true",
        help="When output is a directory, write shards directly from checkpoint outputs instead "
        "of assembling the merged result in memory first. Supported by the pandas and polars "
        "runners; ignored by the arrow runner. Either way the directory is written as one "
        "parquet file per shard (based on --num-shards). On the pandas and polars runners "
        "this also makes --global-resume a no-op: per-shard checkpoint resume alone already "
        "covers it, as long as --num-shards stays fixed across resumes.",
    )

    if not cli_args:
        return parser.parse_args()
    return parser.parse_args(args=cli_args)


def build_job_from_args(args) -> tuple[type[SwarmJob], dict]:
    cls_path = args.job_class or os.environ["JOB_CLASS"]
    model = args.model or os.environ["MODEL"]
    endpoint = args.endpoint or os.environ["ENDPOINT"]
    job_params = json.loads(args.job_kwargs or os.getenv("JOB_KWARGS", "{}"))
    if getattr(args, "id_column", None):
        job_params["id_column_name"] = args.id_column
    kwargs = job_params.pop("kwargs", {})

    job_cls = _load_cls(cls_path)
    job_kwargs = {"endpoint": endpoint, "model": model, **job_params, **kwargs}
    return job_cls, job_kwargs


async def _amain(cli_args: list[str] | argparse.Namespace | None = None):
    args = parse_args(cli_args)
    in_path: Path = args.input_parquet or Path(os.environ["INPUT_PARQUET"])
    out_path: Path = args.output_parquet or Path(os.environ["OUTPUT_PARQUET"])
    job_cls, job_kwargs = build_job_from_args(args)
    backend_name = job_kwargs.get("data_backend")
    backend_read_kwargs = job_kwargs.get("backend_read_kwargs") or {}
    backend_write_kwargs = job_kwargs.get("backend_write_kwargs") or {}
    native_backend = job_kwargs.get("native_backend")
    runner_choice = getattr(args, "runner", "pandas")
    engine_choice = getattr(args, "engine", None)

    if not isinstance(backend_read_kwargs, dict):
        raise ValueError("backend_read_kwargs must be a dict if provided")
    if not isinstance(backend_write_kwargs, dict):
        raise ValueError("backend_write_kwargs must be a dict if provided")

    try:
        backend = get_backend(backend_name)
    except BackendError as exc:
        raise RuntimeError(str(exc)) from exc

    if native_backend is None and backend.name == "ray":
        native_backend = True
        ray_address = (
            args.ray_address
            or os.environ.get("DOMYN_SWARM_RAY_ADDRESS")
            or os.environ.get("RAY_ADDRESS")
        )
        if not ray_address:
            raise ValueError(
                "Ray backend requires an explicit ray address (set --ray-address, "
                "DOMYN_SWARM_RAY_ADDRESS, or RAY_ADDRESS)."
            )
        os.environ["DOMYN_SWARM_RAY_ADDRESS"] = ray_address

    data_in = backend.read(in_path, limit=args.limit, **backend_read_kwargs)
    tag = args.checkpoint_tag or (
        _parquet_hash(in_path) + hashlib.sha256(str(out_path).encode("utf-8")).hexdigest()
    )

    def make_job():
        return job_cls(**job_kwargs)

    # Resolve output columns for new-style (fallback to legacy CLI flag)
    output_cols = None
    if hasattr(job_cls, "output_cols"):
        o = job_cls.output_cols  # type: ignore[attr-defined]
        output_cols = o if isinstance(o, list) else [o]
    elif "output_cols" in job_kwargs:
        o = job_kwargs["output_cols"]
        output_cols = o if isinstance(o, list) else [o]

    nshards = getattr(args, "num_shards", 1)

    checkpointing = not args.no_checkpointing
    no_resume = args.no_resume
    if not checkpointing and no_resume:
        raise ValueError("--no-resume cannot be combined with --no-checkpointing.")

    # Derive a default store URI from checkpoint dir (local file://); keeps legacy alive.
    # If --no-resume is set, generate a fresh store name to avoid mixing with older runs.
    store_uri = None
    if checkpointing:
        store_name = f"{job_cls.__name__}_{tag}"
        if no_resume:
            store_name = f"{store_name}_{str(ULID()).lower()}"
        ckp_base = Path(args.checkpoint_dir) / f"{store_name}.parquet"
        store_uri = f"file://{ckp_base}"

    logger.info(
        "Running job %s with model %s on backend %s (native_backend=%s) "
        "with checkpointing=%s (store_uri=%s, no_resume=%s)",
        job_cls.__name__,
        job_kwargs.get("model"),
        backend.name,
        native_backend,
        checkpointing,
        store_uri,
        no_resume,
    )
    logger.info("Checkpoint will be stored in %s", store_uri)

    result = await run_job_unified(
        make_job,
        data_in,
        input_col=job_kwargs.get("input_column_name", "messages"),
        output_cols=output_cols,
        nshards=nshards,
        shard_mode=args.shard_mode,
        global_resume=bool(getattr(args, "global_resume", False)),
        store_uri=store_uri,  # used by new-style
        checkpoint_every=args.checkpoint_interval,
        data_backend=backend.name,
        native_backend=native_backend,
        checkpointing=checkpointing,
        runner=runner_choice,
        engine=engine_choice,
        ray_address=args.ray_address,
        output_path=out_path,
        shard_output=bool(getattr(args, "shard_output", False)),
    )

    if result is None:
        return

    _write_result(backend, result, out_path, nshards, backend_write_kwargs, runner_choice)


def main(cli_args: list[str] | None = None):
    args = parse_args(cli_args or sys.argv[1:])
    asyncio.run(_amain(args))


if __name__ == "__main__":
    main()
