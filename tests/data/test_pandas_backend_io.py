# SPDX-FileCopyrightText: 2025-2026 Domyn
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pytest

from domyn_swarm.data.backends.pandas_backend import PandasBackend


@pytest.fixture
def sample_df():
    return pd.DataFrame({"col1": [1, 2], "col2": ["a", "b"]})


def test_load_and_save_parquet(tmp_path, sample_df):
    file_path = tmp_path / "data.parquet"
    PandasBackend().write(sample_df, file_path)
    loaded = PandasBackend().read(file_path)
    pd.testing.assert_frame_equal(loaded, sample_df)


def test_load_and_save_csv(tmp_path, sample_df):
    file_path = tmp_path / "data.csv"
    PandasBackend().write(sample_df, file_path)
    loaded = PandasBackend().read(file_path)
    pd.testing.assert_frame_equal(loaded, sample_df)


def test_load_and_save_jsonl(tmp_path, sample_df):
    file_path = tmp_path / "data.jsonl"
    PandasBackend().write(sample_df, file_path)
    loaded = PandasBackend().read(file_path)
    pd.testing.assert_frame_equal(loaded, sample_df)


def test_save_dataframe_dir_sharded(tmp_path, sample_df):
    out_dir = tmp_path / "out"
    PandasBackend().write(sample_df, out_dir, nshards=2)
    files = sorted(out_dir.glob("*.parquet"))
    assert [f.name for f in files] == ["data-0.parquet", "data-1.parquet"]
    loaded = PandasBackend().read(out_dir)
    pd.testing.assert_frame_equal(loaded, sample_df)


def test_load_dataframe_unsupported(tmp_path):
    with pytest.raises(ValueError):
        PandasBackend().read(tmp_path / "data.txt")


def test_save_dataframe_unsupported(tmp_path, sample_df):
    with pytest.raises(ValueError):
        PandasBackend().write(sample_df, tmp_path / "data.unsupported")
