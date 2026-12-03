"""Tests for apantias.inspect HDF5 helpers."""

# Tests exercise h5py's runtime API, which has incomplete stubs in strict mode.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false

from pathlib import Path

import h5py  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
import pytest

from apantias.inspect.h5 import (
    _format_bytes,
    print_dataset_info,
    print_dataset_stats,
    read_dataset_slice,
)


@pytest.fixture
def sample_h5(tmp_path: Path) -> Path:
    h5_file = tmp_path / "sample.h5"
    with h5py.File(h5_file, "w") as f:
        f.create_dataset("signals_mean", data=np.arange(12, dtype="float64").reshape(3, 4))
        f.create_dataset("pixelwise", data=np.ones((5, 5), dtype="float32"))
        group = f.create_group("nested")
        group.create_dataset("extra", data=np.zeros((2, 3)))
    return h5_file


@pytest.fixture
def rect_h5(tmp_path: Path) -> Path:
    """A single 2D (5, 4) dataset for slice tests."""
    h5_file = tmp_path / "rect.h5"
    with h5py.File(h5_file, "w") as f:
        f.create_dataset("ds", data=np.arange(20, dtype="float64").reshape(5, 4))
    return h5_file


def test_print_dataset_info_non_dataset(sample_h5: Path) -> None:
    with pytest.raises(ValueError, match="not a dataset"):
        print_dataset_info(sample_h5, "nested")


def test_print_dataset_stats_non_dataset(sample_h5: Path) -> None:
    with pytest.raises(ValueError, match="not a dataset"):
        print_dataset_stats(sample_h5, "nested")


def test_format_bytes() -> None:
    assert _format_bytes(512) == "512.00 B"
    assert _format_bytes(1024) == "1.00 KB"
    assert _format_bytes(1024**2) == "1.00 MB"
    assert _format_bytes(1024**3) == "1.00 GB"


def test_read_dataset_slice_full(rect_h5: Path) -> None:
    result = read_dataset_slice(rect_h5, "ds")
    np.testing.assert_array_equal(result, np.arange(20, dtype="float64").reshape(5, 4))


def test_read_dataset_slice_single(rect_h5: Path) -> None:
    result = read_dataset_slice(rect_h5, "ds", slice(1, 3))
    np.testing.assert_array_equal(result, np.arange(20, dtype="float64").reshape(5, 4)[1:3, :])


def test_read_dataset_slice_tuple(rect_h5: Path) -> None:
    result = read_dataset_slice(rect_h5, "ds", (slice(0, 2), slice(1, 3)))
    np.testing.assert_array_equal(result, np.arange(20, dtype="float64").reshape(5, 4)[0:2, 1:3])


def test_read_dataset_slice_int_array(rect_h5: Path) -> None:
    result = read_dataset_slice(rect_h5, "ds", np.array([0, 2, 4]))
    np.testing.assert_array_equal(result, np.arange(20, dtype="float64").reshape(5, 4)[[0, 2, 4]])


def test_read_dataset_slice_wrong_rank_raises(rect_h5: Path) -> None:
    with pytest.raises(ValueError, match="does not match dataset rank"):
        read_dataset_slice(rect_h5, "ds", (slice(0, 2),))


def test_read_dataset_slice_non_dataset_raises(sample_h5: Path) -> None:
    with pytest.raises(ValueError, match="not a dataset"):
        read_dataset_slice(sample_h5, "nested")


def test_read_dataset_slice_unsupported_type_raises(rect_h5: Path) -> None:
    with pytest.raises(TypeError, match="Unsupported slice_spec"):
        read_dataset_slice(rect_h5, "ds", "0:2")  # type: ignore[arg-type]
