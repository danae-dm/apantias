"""Tests for apantias.storage.bin and the HDF5 batch reader."""

# h5py has no type stubs; the batch reader returns partially-typed ndarrays.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false

from pathlib import Path
from typing import Any

import h5py  # pyright: ignore[reportMissingTypeStubs]
import numpy as np

from apantias.settings import FrameSettings
from apantias.storage.bin import bin_to_h5
from apantias.storage.hdf5 import _read_h5_batch

ROWS, NREPS, COLS, KEY_INTS = 3, 2, 4, 1
LINES_PER_FRAME = ROWS * NREPS  # 6
KEY_SENTINEL = 65535


def _pixel_value(frame: int, row: int, rep: int, w: int) -> int:
    return (frame * LINES_PER_FRAME + row * NREPS + rep) * 10 + w


def _write_bin(bin_file: Path, n_frames: int) -> None:
    """Write a synthetic binary file with the documented frame layout.

    Each frame block is ``lines_per_frame`` lines; the sentinel sits in the key
    word after the ``cols`` pixel words and marks the first line of a frame. A
    key line is simultaneously the last data line of the previous frame.
    """
    total_lines = 1 + n_frames * LINES_PER_FRAME
    lines = [[0] * COLS + [0] for _ in range(total_lines)]

    for frame in range(n_frames):
        for row in range(ROWS):
            for rep in range(NREPS):
                idx = 1 + frame * LINES_PER_FRAME + (row * NREPS + rep)
                lines[idx] = [_pixel_value(frame, row, rep, w) for w in range(COLS)] + [0]

    # Sentinel marks the first line of every frame (and the terminating line).
    for frame in range(n_frames + 1):
        lines[frame * LINES_PER_FRAME][COLS] = KEY_SENTINEL

    np.array(lines, dtype="uint16").tofile(bin_file)


def test_bin_to_h5_end_to_end_asymmetric(tmp_path: Path) -> None:
    """bin_to_h5 ingests binary data into the documented (frames, rows, reps, cols) layout."""
    n_frames = 2
    bin_file = tmp_path / "raw.bin"
    _write_bin(bin_file, n_frames)

    h5_path = tmp_path / "out.h5"
    frame = FrameSettings(n_frames=n_frames, n_rows=ROWS, n_reps=NREPS, n_cols=COLS)
    bin_to_h5(bin_file, NREPS, h5_path, "data", frame, offset=0, key_ints=KEY_INTS)

    with h5py.File(h5_path, "r") as f:
        ds: Any = f["data"]
        assert tuple(ds.shape) == (n_frames, ROWS, NREPS, COLS)
        assert ds.attrs["nreps"] == NREPS
        assert ds.attrs["n_rows"] == ROWS
        assert ds.attrs["n_cols"] == COLS
        assert ds.attrs["n_frames"] == n_frames
        assert ds.attrs["raw_row_size"] == COLS + KEY_INTS
        data = np.asarray(ds[:])

    for frame_idx in range(n_frames):
        for row in range(ROWS):
            for rep in range(NREPS):
                for w in range(COLS):
                    assert data[frame_idx, row, rep, w] == _pixel_value(frame_idx, row, rep, w)


def test_read_h5_batch_with_frame_and_nreps_indices(tmp_path: Path) -> None:
    """frame_indices (batch-relative) and nreps_indices select the requested axes."""
    h5_path = tmp_path / "data.h5"
    data = np.arange(6 * 3 * 2 * 4, dtype="float64").reshape(6, 3, 2, 4)
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("data", data=data)

    batch = _read_h5_batch(h5_path, "data", 0, 6, frame_indices=[1, 3, 5], nreps_indices=[1])

    expected = data[[1, 3, 5]][:, :, [1], :]
    assert batch.shape == (3, 3, 1, 4)
    np.testing.assert_array_equal(batch, expected)


def test_read_h5_batch_filters_out_of_range_frames(tmp_path: Path) -> None:
    """Frame indices outside the read window are dropped."""
    h5_path = tmp_path / "data.h5"
    data = np.arange(4 * 2 * 2 * 3, dtype="float64").reshape(4, 2, 2, 3)
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("data", data=data)

    batch = _read_h5_batch(h5_path, "data", 0, 2, frame_indices=[1, 3])

    expected = data[[1]]
    assert batch.shape == (1, 2, 2, 3)
    np.testing.assert_array_equal(batch, expected)
