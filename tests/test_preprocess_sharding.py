import pytest

from src.datasets.base import _select_preprocess_paths_for_shard


def test_select_preprocess_paths_for_shard_partitions_by_index():
    paths = [f"cloud_{i}.h5" for i in range(10)]

    assert _select_preprocess_paths_for_shard(paths, 4, 0) == [
        "cloud_0.h5",
        "cloud_4.h5",
        "cloud_8.h5",
    ]
    assert _select_preprocess_paths_for_shard(paths, 4, 3) == [
        "cloud_3.h5",
        "cloud_7.h5",
    ]


def test_select_preprocess_paths_for_shard_rejects_invalid_index():
    with pytest.raises(ValueError, match="shard_index"):
        _select_preprocess_paths_for_shard(["cloud.h5"], 4, 4)
