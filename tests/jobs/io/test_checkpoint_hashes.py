# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pytest

from domyn_swarm.jobs.cli.run import _parquet_hash


def test_parquet_hash_blake2b(parquet_file):
    digest = _parquet_hash(parquet_file, algorithm="blake2b")
    assert isinstance(digest, str)
    assert len(digest) == 8
    assert all(c in "0123456789abcdef" for c in digest)


def test_parquet_hash_sha256(parquet_file):
    digest = _parquet_hash(parquet_file, algorithm="sha256")
    assert isinstance(digest, str)
    assert len(digest) == 8


def test_parquet_hash_md5(parquet_file):
    digest = _parquet_hash(parquet_file, algorithm="md5")
    assert isinstance(digest, str)
    assert len(digest) == 8


def test_parquet_hash_invalid_algorithm(parquet_file):
    with pytest.raises(ValueError):
        _parquet_hash(parquet_file, algorithm="notarealhash")


def test_parquet_hash_identical_files(tmp_path):
    df = pd.DataFrame({"x": [10, 20], "y": [0.1, 0.2]})
    f1 = tmp_path / "file1.parquet"
    f2 = tmp_path / "file2.parquet"
    df.to_parquet(f1)
    df.to_parquet(f2)

    hash1 = _parquet_hash(f1)
    hash2 = _parquet_hash(f2)
    assert hash1 == hash2


def test_parquet_hash_different_files(tmp_path):
    df1 = pd.DataFrame({"x": [1]})
    df2 = pd.DataFrame({"x": [2]})
    f1 = tmp_path / "a.parquet"
    f2 = tmp_path / "b.parquet"
    df1.to_parquet(f1)
    df2.to_parquet(f2)

    hash1 = _parquet_hash(f1)
    hash2 = _parquet_hash(f2)
    assert hash1 != hash2


def test_parquet_hash_brace_range_matches_directory_hash(tmp_path):
    df = pd.DataFrame({"x": [10, 20]})
    for i in range(1, 4):
        df.to_parquet(tmp_path / f"file-{i:04d}.parquet", index=False)

    dir_hash = _parquet_hash(tmp_path)
    pattern_hash = _parquet_hash(tmp_path / "file-{0001..0003}.parquet")
    assert pattern_hash == dir_hash


def test_parquet_hash_glob_matches_directory_hash(tmp_path):
    df = pd.DataFrame({"x": [10, 20]})
    for i in range(1, 4):
        df.to_parquet(tmp_path / f"file-{i:04d}.parquet", index=False)

    dir_hash = _parquet_hash(tmp_path)
    glob_hash = _parquet_hash(tmp_path / "file-*.parquet")
    assert glob_hash == dir_hash


def test_parquet_hash_pattern_no_match_raises(tmp_path):
    with pytest.raises(ValueError, match="No files matched pattern"):
        _parquet_hash(tmp_path / "missing-{0001..0003}.parquet")
