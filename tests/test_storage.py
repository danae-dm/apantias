"""Tests for apantias.storage helpers and zarr utilities.

Geometry is deliberately asymmetric (rows != cols) wherever the detector layout
is involved, so a transposed spatial axis is observable.
"""

# Tests import package-internal helpers and exercise Zarr's runtime API, which
# has incomplete stubs in strict mode.
# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from pathlib import Path

import cloudpickle  # pyright: ignore[reportMissingTypeStubs]
import h5py  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
import pytest
import zarr

from apantias.settings import AnalysisSettings, FrameSettings, RangeSpec
from apantias.storage._helpers import (
    _frame_chunk_size,
    _parse_bin_frames,
    _read_frame_batch,
    _resolve_range_indices,
)
from apantias.storage.hdf5 import load_h5_dataset, split_h5_dataset_path
from apantias.storage.zarr import (
    _blosc_codecs,
    _parse_zarr_path,
    _sharded_frame_codecs,
    get_chunk_info,
    h5_to_zarr,
    print_store_info,
)


def test_resolve_range_indices() -> None:
    spec = RangeSpec(start=0, stop=5, step=1)
    assert _resolve_range_indices(spec, 10) == [0, 1, 2, 3, 4]


def test_frame_chunk_size() -> None:
    # bytes_per_frame = 64 * 200 * 64 * 2 = 1,638,400
    # target 100MB => ~61 frames, rounded down to nearest 10 -> 60
    assert _frame_chunk_size(200, 64, 64, 100 * 1024 * 1024) == 60
    # Tiny target falls back to 1
    assert _frame_chunk_size(200, 64, 64, 1) == 1


def test_frame_chunk_size_float32_dtype() -> None:
    """4-byte data (sign flip widens uint16 to float32) must halve the chunk frame count."""
    # bytes_per_frame = 64 * 200 * 64 * 4 = 3,276,800
    # target 100MB => 32 frames, rounded down to nearest 10 -> 30
    assert _frame_chunk_size(200, 64, 64, 100 * 1024 * 1024, bytes_per_element=4) == 30
    assert _frame_chunk_size(200, 64, 64, 100 * 1024 * 1024, bytes_per_element=4) < _frame_chunk_size(
        200, 64, 64, 100 * 1024 * 1024
    )


def test_frame_chunk_size_asymmetric() -> None:
    # bytes_per_frame = rows * nreps * cols * 2 = 3 * 2 * 4 * 2 = 48
    assert _frame_chunk_size(2, 3, 4, 480) == 10  # 10 frames exactly -> 10
    assert _frame_chunk_size(2, 3, 4, 479) == 9  # below 10, no rounding applied


def test_parse_zarr_path() -> None:
    store, group, ds = _parse_zarr_path("/tmp/data.zarr/group/dataset")
    assert store == "/tmp/data.zarr"
    assert group == "group"
    assert ds == "dataset"


def test_parse_zarr_path_no_group() -> None:
    store, group, ds = _parse_zarr_path("/tmp/data.zarr/dataset")
    assert store == "/tmp/data.zarr"
    assert group is None
    assert ds == "dataset"


def test_parse_zarr_path_missing_dot_zarr() -> None:
    with pytest.raises(ValueError, match=".zarr"):
        _parse_zarr_path("/tmp/data.h5/dataset")


def test_split_h5_dataset_path() -> None:
    assert split_h5_dataset_path("/tmp/offsets.h5/group/ds") == (Path("/tmp/offsets.h5"), "group/ds")
    assert split_h5_dataset_path("/tmp/offsets.H5/ds") == (Path("/tmp/offsets.H5"), "ds")
    assert split_h5_dataset_path("/tmp/offsets.hdf5/group/ds") == (Path("/tmp/offsets.hdf5"), "group/ds")
    # No dataset part: auto-detect the single dataset in the file.
    assert split_h5_dataset_path(Path("/tmp/offsets.h5")) == (Path("/tmp/offsets.h5"), "")
    # Zarr stores are not HDF5 references.
    assert split_h5_dataset_path("/tmp/store.zarr/array") is None


def test_load_h5_dataset(tmp_path: Path) -> None:
    h5_file = tmp_path / "offsets.h5"
    data = np.arange(12, dtype="float64").reshape(3, 4)
    with h5py.File(h5_file, "w") as f:
        f.create_dataset("offset", data=data)

    arr = load_h5_dataset(h5_file, "offset")
    assert arr.shape == (3, 4)
    np.testing.assert_array_equal(np.asarray(arr), data)


def test_load_h5_dataset_auto_detect(tmp_path: Path) -> None:
    h5_file = tmp_path / "single.h5"
    data = np.ones((2, 2))
    with h5py.File(h5_file, "w") as f:
        f.create_dataset("only", data=data)

    arr = load_h5_dataset(h5_file)
    np.testing.assert_array_equal(np.asarray(arr), data)


def test_load_h5_dataset_missing_dataset(tmp_path: Path) -> None:
    h5_file = tmp_path / "offsets.h5"
    with h5py.File(h5_file, "w") as f:
        f.create_dataset("offset", data=np.zeros((2, 2)))

    with pytest.raises(ValueError, match="not found"):
        load_h5_dataset(h5_file, "nope")


def test_load_h5_dataset_auto_detect_no_datasets(tmp_path: Path) -> None:
    h5_file = tmp_path / "empty.h5"
    with h5py.File(h5_file, "w") as f:
        f.create_group("only_a_group")

    with pytest.raises(ValueError, match="exactly one dataset"):
        load_h5_dataset(h5_file)


def test_load_h5_dataset_auto_detect_multiple_datasets(tmp_path: Path) -> None:
    h5_file = tmp_path / "multi.h5"
    with h5py.File(h5_file, "w") as f:
        f.create_dataset("a", data=np.zeros((2, 2)))
        f.create_dataset("b", data=np.zeros((2, 2)))

    with pytest.raises(ValueError, match="exactly one dataset"):
        load_h5_dataset(h5_file)


def test_load_h5_dataset_no_h5py_objects_in_graph(tmp_path: Path) -> None:
    """Regression: a lazily wrapped h5py dataset broke distributed pickling.

    The graph must not reference h5py objects (they cannot be pickled to
    Dask workers); the data must be materialized as a plain ndarray.
    """
    h5_file = tmp_path / "offsets.h5"
    data = np.arange(6, dtype="float64").reshape(2, 3)
    with h5py.File(h5_file, "w") as f:
        f.create_dataset("offset", data=data)

    arr = load_h5_dataset(h5_file, "offset")
    graph_bytes = cloudpickle.dumps(arr.__dask_graph__())  # type: ignore[reportUnknownArgumentType]
    assert isinstance(graph_bytes, bytes)


def test_get_chunk_info(tmp_path: Path) -> None:
    path = tmp_path / "test.zarr"
    zarr.open_array(
        str(path),
        mode="w",
        shape=(10, 7, 4, 6),
        chunks=(5, 7, 4, 6),
        dtype="uint16",
        zarr_format=3,
        codecs=_blosc_codecs(),
    )
    outer, inner = get_chunk_info(str(path))
    assert outer == (5, 7, 4, 6)
    assert inner is None


def test_get_chunk_info_sharded(tmp_path: Path) -> None:
    """A sharding codec exposes a distinct inner chunk shape."""
    path = tmp_path / "sharded.zarr"
    zarr.open_array(
        str(path),
        mode="w",
        shape=(8, 3, 2, 5),
        chunks=(4, 3, 2, 5),
        dtype="uint16",
        zarr_format=3,
        codecs=_sharded_frame_codecs((4, 1, 2, 5)),
    )
    outer, inner = get_chunk_info(str(path))
    assert outer == (4, 3, 2, 5)
    assert inner == (4, 1, 2, 5)


def test_print_store_info(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "store.zarr"
    zarr.open_array(
        str(path),
        mode="w",
        shape=(10, 7, 4, 6),
        chunks=(5, 7, 4, 6),
        dtype="uint16",
        zarr_format=3,
        codecs=_blosc_codecs(),
    )
    print_store_info(str(path))
    captured = capsys.readouterr().out
    assert str(path) in captured
    assert "chunk" in captured


def test_parse_bin_frames(tmp_path: Path) -> None:
    """Build a minimal binary file with 2 frames and verify parsing.

    Frame format: each frame spans ``lines_per_frame`` data lines. The key
    sentinel (65535) lives in the key word right after the ``cols`` pixel
    words and marks the *first* line of each frame. The next frame key appears
    ``lines_per_frame`` lines later, and that key line is also the last data
    line of the current frame.
    """
    # rows=2, nreps=3, cols=2 -> lines_per_frame = 6, raw_row_size = 3
    rows, nreps, cols, key_ints = 2, 3, 2, 1
    lines_per_frame = rows * nreps  # 6
    bin_file = tmp_path / "test.bin"

    data_rows: list[list[int]] = []
    for frame in range(2):
        for i in range(lines_per_frame):
            # The first line of each frame block is the key line.
            if i == 0:
                data_rows.append([0, 0, 65535])
            else:
                line = i - 1
                rep = line % nreps
                row = line // nreps
                data_rows.append([rep, row, frame * 10 + row])
    # Add the final key line that terminates the last frame.
    data_rows.append([0, 0, 65535])

    arr = np.array(data_rows, dtype="uint16")
    arr.tofile(bin_file)

    starts, ends, n_frames = _parse_bin_frames(bin_file, offset=0, nreps=nreps, rows=rows, cols=cols, key_ints=key_ints)
    assert n_frames == 2
    assert len(starts) == 2
    assert len(ends) == 2
    assert list(ends - starts) == [lines_per_frame, lines_per_frame]


def test_parse_bin_frames_asymmetric(tmp_path: Path) -> None:
    """Regression: the key sentinel must be located after the ``cols`` pixel
    words. This only differs from other word positions when rows != cols, so
    the test uses asymmetric dimensions.
    """
    rows, nreps, cols, key_ints = 3, 2, 4, 1
    lines_per_frame = rows * nreps  # 6
    bin_file = tmp_path / "asymmetric.bin"

    data_rows: list[list[int]] = []
    for frame in range(2):
        for i in range(lines_per_frame):
            if i == 0:
                data_rows.append([0] * cols + [65535])
            else:
                data_rows.append([0] * cols + [frame * 100 + i])
    data_rows.append([0] * cols + [65535])

    arr = np.array(data_rows, dtype="uint16")
    arr.tofile(bin_file)

    starts, ends, n_frames = _parse_bin_frames(bin_file, offset=0, nreps=nreps, rows=rows, cols=cols, key_ints=key_ints)
    assert n_frames == 2
    assert list(ends - starts) == [lines_per_frame, lines_per_frame]


def test_read_frame_batch_asymmetric(tmp_path: Path) -> None:
    """Verify the raw-to-4D mapping for asymmetric dimensions.

    Layout contract (see README): output shape is
    (n_frames, n_rows, n_reps, n_cols); a raw line holds the ``cols`` pixel
    values of one readout, and consecutive lines cycle through the
    repetitions (axis 2) fastest, then rows (axis 1).
    """
    rows, nreps, cols, key_ints = 3, 2, 4, 1
    lines_per_frame = rows * nreps  # 6
    raw_row_size = cols + key_ints  # 5
    bin_file = tmp_path / "batch.bin"

    data_rows: list[list[int]] = []
    for i in range(lines_per_frame):
        if i == 0:
            data_rows.append([0] * cols + [65535])
        else:
            line = i - 1
            rep = line % nreps
            row = line // nreps
            pixels = [rep * 100 + row * 10 + w for w in range(cols)]
            data_rows.append(pixels + [0])
    # The terminating key line doubles as the last data line of the frame:
    # its pixel words carry real values, the sentinel sits in the key word.
    last_rep = (lines_per_frame - 1) % nreps
    last_row = (lines_per_frame - 1) // nreps
    data_rows.append([last_rep * 100 + last_row * 10 + w for w in range(cols)] + [65535])

    arr = np.array(data_rows, dtype="uint16")
    arr.tofile(bin_file)

    starts = np.array([0], dtype=np.intp)
    ends = np.array([lines_per_frame], dtype=np.intp)
    out = _read_frame_batch(
        bin_file, 0, starts, ends, 0, 1, nreps, slice(None), cols=cols, rows=rows, raw_row_size=raw_row_size
    )

    assert out.shape == (1, rows, nreps, cols)
    for rep in range(nreps):
        for row in range(rows):
            for w in range(cols):
                assert out[0, row, rep, w] == rep * 100 + row * 10 + w


def test_h5_to_zarr_sign_flip_true(tmp_path: Path) -> None:
    """Test h5_to_zarr with raw_sign_flip=True: data should be negated and dtype should be float32."""
    # Layout: (n_frames, n_rows, n_reps, n_cols) = (2, 3, 2, 4) -> rows != cols.
    h5_path = tmp_path / "input.h5"
    data = np.arange(2 * 3 * 2 * 4, dtype=np.uint16).reshape(2, 3, 2, 4)
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("data", data=data)

    zarr_path = tmp_path / "output.zarr/dataset"

    config = AnalysisSettings(raw_sign_flip=True)
    frame = FrameSettings(n_frames=2, n_rows=3, n_reps=2, n_cols=4)

    result_path = h5_to_zarr(h5_path, str(zarr_path), frame, config)

    z = zarr.open_array(str(result_path), mode="r")
    result = np.asarray(z[:])

    expected = data.astype(np.float32) * -1
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == np.dtype("float32"), f"Expected float32, got {result.dtype}"


def test_h5_to_zarr_sign_flip_false(tmp_path: Path) -> None:
    """Test h5_to_zarr with raw_sign_flip=False: data should be unchanged, dtype uint16."""
    h5_path = tmp_path / "input.h5"
    data = np.arange(2 * 3 * 2 * 4, dtype=np.uint16).reshape(2, 3, 2, 4)
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("data", data=data)

    zarr_path = tmp_path / "output.zarr/dataset"

    config = AnalysisSettings(raw_sign_flip=False)
    frame = FrameSettings(n_frames=2, n_rows=3, n_reps=2, n_cols=4)

    result_path = h5_to_zarr(h5_path, str(zarr_path), frame, config)

    z = zarr.open_array(str(result_path), mode="r")
    result = np.asarray(z[:])

    np.testing.assert_array_equal(result, data)
    assert result.dtype == np.dtype("uint16"), f"Expected uint16, got {result.dtype}"


def test_h5_to_zarr_slicing(tmp_path: Path) -> None:
    """frames_range and nreps_range select the written subset in order."""
    h5_path = tmp_path / "input.h5"
    data = np.arange(6 * 3 * 4 * 5, dtype=np.uint16).reshape(6, 3, 4, 5)
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("data", data=data)

    frame = FrameSettings(n_frames=6, n_rows=3, n_reps=4, n_cols=5)
    analysis = AnalysisSettings(
        raw_sign_flip=False,
        nreps_range=RangeSpec(start=0, stop=2, step=1),
        frames_range=RangeSpec(start=1, stop=5, step=2),
    )

    zarr_path = tmp_path / "sliced.zarr/ds"
    result_path = h5_to_zarr(h5_path, str(zarr_path), frame, analysis)

    result = np.asarray(zarr.open_array(str(result_path), mode="r")[:])
    expected = data[[1, 3]][:, :, [0, 1], :]
    assert result.shape == (2, 3, 2, 5)
    np.testing.assert_array_equal(result, expected)


def test_h5_to_zarr_step_ranges_with_sign_flip(tmp_path: Path) -> None:
    """frames_range and nreps_range with step != 1 select (and negate) the right values.

    With the sign flip the output dtype must be float32 holding the negated
    selection of exactly the configured frames and repetitions.
    """
    h5_path = tmp_path / "input.h5"
    data = np.arange(7 * 3 * 5 * 4, dtype=np.uint16).reshape(7, 3, 5, 4)
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("data", data=data)

    frame = FrameSettings(n_frames=7, n_rows=3, n_reps=5, n_cols=4)
    analysis = AnalysisSettings(
        raw_sign_flip=True,
        nreps_range=RangeSpec(start=1, stop=5, step=2),  # reps 1, 3
        frames_range=RangeSpec(start=0, stop=7, step=3),  # frames 0, 3, 6
    )

    zarr_path = tmp_path / "stepped.zarr/ds"
    result_path = h5_to_zarr(h5_path, str(zarr_path), frame, analysis)

    result = np.asarray(zarr.open_array(str(result_path), mode="r")[:])
    expected = data[[0, 3, 6]][:, :, [1, 3], :].astype(np.float32) * -1
    assert result.shape == (3, 3, 2, 4)
    assert result.dtype == np.dtype("float32")
    np.testing.assert_array_equal(result, expected)


def test_h5_to_zarr_batched_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The store_batch_size path writes the same data as the one-shot store."""

    # Force one frame per chunk so multiple blocks exist and the batched
    # da.store(regions=...) branch is actually exercised.
    def _one_frame_chunk(*args: object, **kwargs: object) -> int:
        return 1

    monkeypatch.setattr("apantias.storage.zarr._frame_chunk_size", _one_frame_chunk)

    h5_path = tmp_path / "input.h5"
    data = np.arange(5 * 2 * 2 * 3, dtype=np.uint16).reshape(5, 2, 2, 3)
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("data", data=data)

    frame = FrameSettings(n_frames=5, n_rows=2, n_reps=2, n_cols=3)
    analysis = AnalysisSettings(raw_sign_flip=False)

    zarr_path = tmp_path / "batched.zarr/ds"
    result_path = h5_to_zarr(h5_path, str(zarr_path), frame, analysis, store_batch_size=2)

    result = np.asarray(zarr.open_array(str(result_path), mode="r")[:])
    np.testing.assert_array_equal(result, data)
