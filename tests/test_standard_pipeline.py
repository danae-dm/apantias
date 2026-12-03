"""Tests for internal helpers of StandardPipeline."""

# Tests exercise package-internal helpers and Dask/Zarr's runtime API, which has
# incomplete stubs in strict mode. Relaxed per this module's header.
# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from collections.abc import Iterator
from pathlib import Path

import dask.array as da
import h5py  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
import pytest
import zarr
from distributed import Client

from apantias.pipelines import StandardPipeline
from apantias.settings import AnalysisSettings, AppSettings, FrameSettings

# Asymmetric geometry: all dimensions distinct.
N_FRAMES, N_ROWS, N_REPS, N_COLS = 2, 3, 2, 4


@pytest.fixture(scope="module")
def client() -> Iterator[Client]:
    """A lightweight in-process Dask client for _write_to_zarr."""
    with Client(processes=False, n_workers=1, threads_per_worker=2, dashboard_address=None) as c:
        yield c


def _config(tmp_path: Path, **analysis_kwargs: object) -> AppSettings:
    return AppSettings(
        frame=FrameSettings(n_frames=N_FRAMES, n_rows=N_ROWS, n_reps=N_REPS, n_cols=N_COLS),
        analysis=AnalysisSettings(zarr_temp=tmp_path / "temp.zarr", **analysis_kwargs),  # type: ignore[arg-type]
    )


def test_load_offset_without_ext_offset(tmp_path: Path) -> None:
    """Without ext_offset the applied offset is a zero array of shape (n_rows, n_cols)."""
    pipeline = StandardPipeline(_config(tmp_path))
    offset = pipeline._load_offset()
    assert offset.shape == (N_ROWS, N_COLS)
    np.testing.assert_array_equal(np.asarray(offset.compute()), 0)


def test_load_offset_from_hdf5(tmp_path: Path) -> None:
    ext = tmp_path / "ext_offset.h5"
    data = np.arange(N_ROWS * N_COLS, dtype="float64").reshape(N_ROWS, N_COLS)
    with h5py.File(ext, "w") as f:
        f.create_dataset("offset", data=data)

    pipeline = StandardPipeline(_config(tmp_path, ext_offset=Path(f"{ext}/offset")))
    offset = pipeline._load_offset()
    np.testing.assert_array_equal(np.asarray(offset.compute()), data)


def test_load_offset_from_zarr(tmp_path: Path) -> None:
    ext = tmp_path / "ext_offset.zarr"
    data = np.arange(N_ROWS * N_COLS, dtype="float64").reshape(N_ROWS, N_COLS)
    zarr.open_array(str(ext), mode="w", shape=data.shape, chunks=data.shape, dtype="float64", zarr_format=3)[:] = data

    pipeline = StandardPipeline(_config(tmp_path, ext_offset=ext))
    offset = pipeline._load_offset()
    np.testing.assert_array_equal(np.asarray(offset.compute()), data)


def test_resolve_offset_uses_median_without_external(tmp_path: Path) -> None:
    pipeline = StandardPipeline(_config(tmp_path))
    median = da.from_array(np.ones((N_ROWS, N_REPS, N_COLS)), chunks=(N_ROWS, N_REPS, N_COLS))  # type: ignore[reportArgumentType]
    assert pipeline._resolve_offset({"median": median}) is median


def test_resolve_offset_uses_external(tmp_path: Path) -> None:
    ext = tmp_path / "ext_offset.zarr"
    zarr.open_array(str(ext), mode="w", shape=(N_ROWS, N_COLS), chunks=(N_ROWS, N_COLS), dtype="float64", zarr_format=3)
    pipeline = StandardPipeline(_config(tmp_path, ext_offset=ext))
    median = da.from_array(np.ones((N_ROWS, N_REPS, N_COLS)), chunks=(N_ROWS, N_REPS, N_COLS))  # type: ignore[reportArgumentType]
    result = pipeline._resolve_offset({"median": median})
    assert result.shape == (N_ROWS, N_COLS)


def test_declare_stages_names_and_archive_flags(tmp_path: Path) -> None:
    stages = StandardPipeline(_config(tmp_path))._declare_stages()
    assert [s.name for s in stages] == [
        "median",
        "offset_corr",
        "common_modes",
        "signals_corr",
        "slopes",
        "signals_slope_corr",
        "signals",
    ]
    assert {s.name for s in stages if s.is_archived} == {"median", "slopes", "signals_slope_corr", "signals"}


def test_write_to_zarr_preserves_chunks(tmp_path: Path, client: Client) -> None:
    pipeline = StandardPipeline(_config(tmp_path))
    data = np.arange(N_FRAMES * N_ROWS * N_REPS * N_COLS, dtype="float64").reshape(N_FRAMES, N_ROWS, N_REPS, N_COLS)
    arr = da.from_array(data, chunks=(N_FRAMES, N_ROWS, N_REPS, N_COLS))  # type: ignore[reportArgumentType]

    target = tmp_path / "written.zarr"
    pipeline._write_to_zarr(arr, target, client)

    out = zarr.open_array(str(target), mode="r")
    assert out.shape == (N_FRAMES, N_ROWS, N_REPS, N_COLS)
    assert out.chunks == (N_FRAMES, N_ROWS, N_REPS, N_COLS)
    np.testing.assert_array_equal(np.asarray(out[:]), data)


def test_to_pipeline_registry(tmp_path: Path) -> None:
    pipeline = StandardPipeline(_config(tmp_path))
    stages = pipeline._declare_stages()

    # _to_pipeline_registry reads each stage from its on-disk zarr path.
    for stage in stages:
        zarr.open_array(
            str(pipeline.paths.temp_root / stage.output_name),
            mode="w",
            shape=(2, 2),
            chunks=(2, 2),
            dtype="float64",
            zarr_format=3,
        )

    registry = pipeline._to_pipeline_registry(stages)

    assert {s.name for s in registry.archived()} == {"median", "slopes", "signals_slope_corr", "signals"}
    assert registry.stage("median").description == "Pixel-wise median across frames"
