"""Tests for apantias.processing.rechunk."""

# Tests exercise Zarr's runtime API; its stubs are incomplete in strict mode.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false

from pathlib import Path

import numpy as np
import zarr

from apantias.processing.rechunk import rechunk_to_pixels

# Deliberately asymmetric detector geometry (frames, rows, reps, cols all distinct).
N_FRAMES, N_ROWS, N_REPS, N_COLS = 2, 3, 4, 5


def test_rechunk_to_pixels(tmp_path: Path) -> None:
    source = tmp_path / "src.zarr"
    target = tmp_path / "dst.zarr"
    data = np.arange(N_FRAMES * N_ROWS * N_REPS * N_COLS).reshape(N_FRAMES, N_ROWS, N_REPS, N_COLS).astype("uint16")
    zarr.open_array(
        str(source),
        mode="w",
        shape=data.shape,
        chunks=(N_FRAMES, N_ROWS, N_REPS, N_COLS),
        dtype="uint16",
        zarr_format=3,
    )
    arr = zarr.open_array(str(source), mode="r+")
    arr[:] = data

    rechunk_to_pixels(source, target, row_batch=2)

    result = zarr.open_array(str(target), mode="r")[:]
    np.testing.assert_array_equal(result, data)
    # One chunk per (row, column) pixel: all frames and reps, a single row/col.
    assert zarr.open_array(str(target), mode="r").chunks == (N_FRAMES, 1, N_REPS, 1)
