"""Tests for the HDF5 archive writer (storage.hdf5)."""

# h5py/zarr ship incomplete stubs; relax strict unknown-type checks here.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false

from pathlib import Path
from typing import Any

import dask.array as da
import h5py  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
import pytest
import zarr

from apantias.settings import AnalysisSettings, AppSettings
from apantias.storage.hdf5 import _archive_chunk_shape, write_analysis_outputs_to_h5
from apantias.storage.outputs import ARCHIVE, Pipeline


def test_archive_chunk_shape_fits_single_chunk() -> None:
    # 4*3*2*5 * 4 bytes = 480 bytes < 1 MB -> single chunk covering the array.
    assert _archive_chunk_shape((4, 3, 2, 5), np.dtype("float32"), 10**6) == (4, 3, 2, 5)


def test_archive_chunk_shape_chunks_along_frames() -> None:
    # bytes_per_frame = 3*2*5*4 = 120; threshold 1200 -> 10 frames per chunk.
    assert _archive_chunk_shape((1000, 3, 2, 5), np.dtype("float32"), 1200) == (10, 3, 2, 5)


def test_archive_chunk_shape_empty_shape() -> None:
    assert _archive_chunk_shape((), np.dtype("float64"), 100) == ()


def test_write_analysis_outputs_to_h5(tmp_path: Path) -> None:
    analysis = AnalysisSettings(zarr_temp=tmp_path / "temp.zarr")
    pipeline = Pipeline(analysis)
    data = np.arange(4 * 3 * 2 * 5, dtype="float32").reshape(4, 3, 2, 5)

    arr = da.from_array(data, chunks=(4, 3, 2, 5))  # type: ignore[reportArgumentType]
    pipeline.declare("median", arr, "Pixel median", tags=[ARCHIVE])
    pipeline.declare("scratch", arr, "Intermediate not archived")

    # write_analysis_outputs_to_h5 reads the archived stage from its zarr path.
    zarr.open_array(
        str(pipeline.path("median")), mode="w", shape=data.shape, chunks=data.shape, dtype="float32", zarr_format=3
    )[:] = data

    h5_path = tmp_path / "archive.h5"
    write_analysis_outputs_to_h5(pipeline, h5_path, config=AppSettings(analysis=analysis))

    with h5py.File(h5_path, "r") as f:
        assert "median" in f
        assert "scratch" not in f
        ds: Any = f["median"]
        assert tuple(ds.shape) == (4, 3, 2, 5)
        assert ds.attrs["description"] == "Pixel median"
        assert ds.compression == "gzip"  # single chunk -> gzip
        assert tuple(ds.chunks) == (4, 3, 2, 5)
        np.testing.assert_array_equal(np.asarray(ds[:]), data)
        assert "settings" in f  # self-documenting archive


def test_write_analysis_outputs_copies_stage_attrs(tmp_path: Path) -> None:
    """Extra stage attrs (e.g. fit parameter labels) land on the HDF5 dataset."""
    analysis = AnalysisSettings(zarr_temp=tmp_path / "temp.zarr")
    pipeline = Pipeline(analysis)
    data = np.zeros((2, 2, 3), dtype="float64")
    arr = da.from_array(data, chunks=data.shape)  # type: ignore[reportArgumentType]
    pipeline.declare(
        "pixel_fit",
        arr,
        "Per-pixel fit",
        tags=[ARCHIVE],
        attrs={"param_names": ["w1", "w2", "sigma"], "source_stage": "signals"},
    )
    zarr.open_array(
        str(pipeline.path("pixel_fit")), mode="w", shape=data.shape, chunks=data.shape, dtype="float64", zarr_format=3
    )[:] = data

    h5_path = tmp_path / "archive.h5"
    write_analysis_outputs_to_h5(pipeline, h5_path, config=AppSettings(analysis=analysis))

    with h5py.File(h5_path, "r") as f:
        ds: Any = f["pixel_fit"]
        assert [str(x) for x in ds.attrs["param_names"]] == ["w1", "w2", "sigma"]
        assert ds.attrs["source_stage"] == "signals"


def test_write_analysis_outputs_uses_archive_chunks(tmp_path: Path) -> None:
    """A stage can override the automatic archive chunk shape."""
    analysis = AnalysisSettings(zarr_temp=tmp_path / "temp.zarr")
    pipeline = Pipeline(analysis)
    data = np.zeros((6, 8), dtype="float64")
    arr = da.from_array(data, chunks=data.shape)  # type: ignore[reportArgumentType]
    pipeline.declare("spatial", arr, "Spatial map", tags=[ARCHIVE], archive_chunks=(2, 4))
    zarr.open_array(
        str(pipeline.path("spatial")), mode="w", shape=data.shape, chunks=data.shape, dtype="float64", zarr_format=3
    )[:] = data

    h5_path = tmp_path / "archive.h5"
    write_analysis_outputs_to_h5(pipeline, h5_path, config=AppSettings(analysis=analysis))

    with h5py.File(h5_path, "r") as f:
        ds: Any = f["spatial"]
        assert tuple(ds.shape) == (6, 8)
        assert tuple(ds.chunks) == (2, 4)
        assert ds.compression == "lzf"


def test_write_analysis_outputs_rejects_bad_archive_chunks(tmp_path: Path) -> None:
    """archive_chunks must divide the array shape along each axis."""
    analysis = AnalysisSettings(zarr_temp=tmp_path / "temp.zarr")
    pipeline = Pipeline(analysis)
    data = np.zeros((6, 8), dtype="float64")
    arr = da.from_array(data, chunks=data.shape)  # type: ignore[reportArgumentType]
    pipeline.declare("spatial", arr, "Spatial map", tags=[ARCHIVE], archive_chunks=(2, 5))
    zarr.open_array(
        str(pipeline.path("spatial")), mode="w", shape=data.shape, chunks=data.shape, dtype="float64", zarr_format=3
    )[:] = data

    h5_path = tmp_path / "archive.h5"
    with pytest.raises(ValueError, match="does not divide"):
        write_analysis_outputs_to_h5(pipeline, h5_path, config=AppSettings(analysis=analysis))
