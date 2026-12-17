"""Tests for apantias.processing.stats.

Every test uses deliberately asymmetric detector geometry: the layout is
(n_frames, n_rows, n_reps, n_cols) with all four dimensions distinct, so a
transposed spatial axis (rows <-> cols) would change the result and be caught.
"""

# Zarr's stubs report open_array as partially unknown in strict mode; this is a
# test file, so we relax that check rather than cluttering each assertion.
# pyright: reportUnknownMemberType=false

from pathlib import Path

import dask.array as da
import numpy as np
import numpy.typing as npt
import pytest
import zarr

from apantias.processing.stats import (
    compute_common_modes,
    compute_median,
    compute_offset_corr,
    compute_signals_mean,
    compute_slopes,
    mask_bad_slopes,
    subtract,
)

N_FRAMES, N_ROWS, N_REPS, N_COLS = 3, 2, 4, 5


def _read_zarr(path: Path) -> npt.NDArray[np.float64]:
    """Read a zarr array as a float64 ndarray."""
    arr = zarr.open_array(str(path), mode="r")
    return np.asarray(arr[:], dtype=np.float64)


def _from_array(data: npt.NDArray[np.float64], chunks: tuple[int, ...]) -> da.Array:
    """Wrap da.from_array with a typed chunks parameter.

    dask's runtime signature accepts tuple chunk specifications, but Pyright
    infers the parameter as ``str`` because the default is ``auto``.
    """
    return da.from_array(data, chunks=chunks)  # type: ignore[reportArgumentType]


def _data() -> npt.NDArray[np.float64]:
    return np.arange(N_FRAMES * N_ROWS * N_REPS * N_COLS, dtype=np.float64).reshape(N_FRAMES, N_ROWS, N_REPS, N_COLS)


def test_compute_median(tmp_path: Path) -> None:
    data = _data()
    d = _from_array(data, chunks=(N_FRAMES, N_ROWS, N_REPS, N_COLS))
    out = tmp_path / "median.zarr"
    compute_median(d).to_zarr(out, overwrite=True)  # type: ignore[reportUnknownMemberType]
    result = _read_zarr(out)
    expected = np.median(data, axis=0)  # reduce over frames
    assert result.shape == (N_ROWS, N_REPS, N_COLS)
    np.testing.assert_allclose(result, expected)


def test_compute_offset_corr(tmp_path: Path) -> None:
    """Test offset correction with 2D and 3D offsets (no median subtraction)."""
    data: npt.NDArray[np.float64] = np.ones((N_FRAMES, N_ROWS, N_REPS, N_COLS), dtype=np.float64) * 10
    d = _from_array(data, chunks=(N_FRAMES, N_ROWS, N_REPS, N_COLS))

    # Test with 2D offset (should broadcast over frames and reps)
    offset_2d: npt.NDArray[np.float64] = np.full((N_ROWS, N_COLS), 3.0, dtype=np.float64)
    o = _from_array(offset_2d, chunks=(N_ROWS, N_COLS))
    out = tmp_path / "offset_corr_2d.zarr"
    result_arr = compute_offset_corr(d, o)  # type: ignore[reportUnknownArgumentType]
    result_arr.to_zarr(out, overwrite=True)  # type: ignore[reportUnknownMemberType]
    result = _read_zarr(out)
    expected = data - offset_2d[None, :, None, :]
    np.testing.assert_allclose(result, expected)

    # Test with 3D offset (different offset per rep)
    offset_3d: npt.NDArray[np.float64] = np.full((N_ROWS, N_REPS, N_COLS), 2.0, dtype=np.float64)
    o3 = _from_array(offset_3d, chunks=(N_ROWS, N_REPS, N_COLS))
    out3 = tmp_path / "offset_corr_3d.zarr"
    result_arr3 = compute_offset_corr(d, o3)  # type: ignore[reportUnknownArgumentType]
    result_arr3.to_zarr(out3, overwrite=True)  # type: ignore[reportUnknownMemberType]
    result3 = _read_zarr(out3)
    expected3 = data - offset_3d[None, ...]
    np.testing.assert_allclose(result3, expected3)


def test_compute_offset_corr_rejects_bad_shapes() -> None:
    """Offsets that are not 2D (n_rows, n_cols) or 3D (n_rows, n_reps, n_cols) fail."""
    data: npt.NDArray[np.float64] = np.zeros((N_FRAMES, N_ROWS, N_REPS, N_COLS), dtype=np.float64)
    d = _from_array(data, chunks=(N_FRAMES, N_ROWS, N_REPS, N_COLS))

    offset_1d = _from_array(np.zeros(N_ROWS, dtype=np.float64), chunks=(N_ROWS,))
    with pytest.raises(ValueError, match="must be 2D"):
        compute_offset_corr(d, offset_1d)  # type: ignore[reportUnknownArgumentType]

    offset_2d_bad = _from_array(np.zeros((N_ROWS, N_COLS + 1), dtype=np.float64), chunks=(N_ROWS, N_COLS + 1))
    with pytest.raises(ValueError, match="does not match"):
        compute_offset_corr(d, offset_2d_bad)  # type: ignore[reportUnknownArgumentType]

    offset_3d_bad = _from_array(
        np.zeros((N_ROWS, N_REPS, N_COLS + 1), dtype=np.float64), chunks=(N_ROWS, N_REPS, N_COLS + 1)
    )
    with pytest.raises(ValueError, match="does not match"):
        compute_offset_corr(d, offset_3d_bad)  # type: ignore[reportUnknownArgumentType]


def test_compute_common_modes(tmp_path: Path) -> None:
    data = _data()
    d = _from_array(data, chunks=(N_FRAMES, N_ROWS, N_REPS, N_COLS))
    out = tmp_path / "common_modes.zarr"
    compute_common_modes(d).to_zarr(out, overwrite=True)  # type: ignore[reportUnknownMemberType]
    result = _read_zarr(out)
    # The implementation reduces over the pixel axis (axis 3) per frame/row/rep.
    expected = np.median(data, axis=3)
    assert result.shape == (N_FRAMES, N_ROWS, N_REPS)
    np.testing.assert_allclose(result, expected)


def test_subtract(tmp_path: Path) -> None:
    data: npt.NDArray[np.float64] = np.ones((N_FRAMES, N_ROWS, N_REPS, N_COLS), dtype=np.float64) * 4
    common: npt.NDArray[np.float64] = np.ones((N_FRAMES, N_ROWS, N_REPS), dtype=np.float64)
    d = _from_array(data, chunks=(N_FRAMES, N_ROWS, N_REPS, N_COLS))
    c = _from_array(common, chunks=(N_FRAMES, N_ROWS, N_REPS))
    out = tmp_path / "signals.zarr"
    subtract(d, c).to_zarr(out, overwrite=True)  # type: ignore[reportUnknownMemberType]
    result = _read_zarr(out)
    expected = data - common[:, :, :, None]
    np.testing.assert_allclose(result, expected)


def test_compute_signals_mean(tmp_path: Path) -> None:
    data = _data()
    d = _from_array(data, chunks=(N_FRAMES, N_ROWS, N_REPS, N_COLS))
    out = tmp_path / "signals_mean.zarr"
    compute_signals_mean(d).to_zarr(out, overwrite=True)  # type: ignore[reportUnknownMemberType]
    result = _read_zarr(out)
    expected = np.mean(data, axis=2)  # mean over reps
    assert result.shape == (N_FRAMES, N_ROWS, N_COLS)
    np.testing.assert_allclose(result, expected)


def test_compute_slopes(tmp_path: Path) -> None:
    # Data linear in reps: slope should be 1.0 for every pixel.
    data: npt.NDArray[np.float64] = np.zeros((N_FRAMES, N_ROWS, N_REPS, N_COLS), dtype=np.float64)
    for i in range(N_REPS):
        data[:, :, i, :] = i
    d = _from_array(data, chunks=(N_FRAMES, N_ROWS, N_REPS, N_COLS))
    out = tmp_path / "slopes.zarr"
    compute_slopes(d).to_zarr(out, overwrite=True)  # type: ignore[reportUnknownMemberType]
    result = _read_zarr(out)
    assert result.shape == (N_FRAMES, N_ROWS, N_COLS)
    np.testing.assert_allclose(result, 1.0, atol=1e-10)


def test_compute_slopes_with_rep_start_and_step(tmp_path: Path) -> None:
    """Slopes are fitted against the actual repetition indices, not array positions.

    nreps_range(start=1, step=2) selects reps 1, 3, 5, 7. Data whose value
    equals the actual rep index must give slope 1.0; fitting against the raw
    positions 0..3 (the old behaviour) would report 2.0.
    """
    rep_indices = [1, 3, 5, 7]  # start=1, step=2
    data: npt.NDArray[np.float64] = np.empty((N_FRAMES, N_ROWS, len(rep_indices), N_COLS), dtype=np.float64)
    for pos, rep_index in enumerate(rep_indices):
        data[:, :, pos, :] = rep_index  # value == actual rep index -> slope 1.0

    d = _from_array(data, chunks=(N_FRAMES, N_ROWS, len(rep_indices), N_COLS))
    out = tmp_path / "slopes_stepped.zarr"
    compute_slopes(d, rep_start=1, rep_step=2).to_zarr(out, overwrite=True)  # type: ignore[reportUnknownMemberType]
    np.testing.assert_allclose(_read_zarr(out), 1.0, atol=1e-10)

    # Default (positions 0..3 as indices) would yield slope 2.0: the fix is observable.
    out_default = tmp_path / "slopes_default.zarr"
    compute_slopes(d).to_zarr(out_default, overwrite=True)  # type: ignore[reportUnknownMemberType]
    np.testing.assert_allclose(_read_zarr(out_default), 2.0, atol=1e-10)


def test_mask_bad_slopes_scaled_mad(tmp_path: Path) -> None:
    """Outlier pixels are masked across all repetitions using scaled MAD."""
    signals = np.ones((N_FRAMES, N_ROWS, N_REPS, N_COLS), dtype=np.float64)
    slopes = np.zeros((N_FRAMES, N_ROWS, N_COLS), dtype=np.float64)
    slopes[0, 0, 0] = 100.0  # extreme outlier

    s = _from_array(signals, chunks=(N_FRAMES, N_ROWS, N_REPS, N_COLS))
    slopes_d = _from_array(slopes, chunks=(N_FRAMES, N_ROWS, N_COLS))

    out = tmp_path / "masked.zarr"
    result = mask_bad_slopes(slopes_d, s, slope_threshold=3.0)
    result.to_zarr(out, overwrite=True)  # type: ignore[reportUnknownMemberType]
    result_np = _read_zarr(out)

    # Bad pixel: all repetitions masked
    assert np.isnan(result_np[0, 0, :, 0]).all()
    # Other pixels: unchanged
    assert not np.isnan(result_np[1, 1, :, 1]).any()


def test_mask_bad_slopes_disabled(tmp_path: Path) -> None:
    """When slope_threshold is 0 the input signal is returned unchanged."""
    signals = np.ones((N_FRAMES, N_ROWS, N_REPS, N_COLS), dtype=np.float64)
    slopes = np.zeros((N_FRAMES, N_ROWS, N_COLS), dtype=np.float64)
    s = _from_array(signals, chunks=(N_FRAMES, N_ROWS, N_REPS, N_COLS))
    slopes_d = _from_array(slopes, chunks=(N_FRAMES, N_ROWS, N_COLS))

    out = tmp_path / "masked_disabled.zarr"
    result = mask_bad_slopes(slopes_d, s, slope_threshold=0.0)
    result.to_zarr(out, overwrite=True)  # type: ignore[reportUnknownMemberType]
    result_np = _read_zarr(out)

    np.testing.assert_array_equal(result_np, signals)


def test_mask_bad_slopes_tolerates_nan_slopes(tmp_path: Path) -> None:
    """NaN slopes must not raise: NaN pixels are never outliers, real outliers still are.

    Stages after common-mode correction are required to tolerate NaNs (an
    external offset with a NaN propagates through common modes into the
    slopes), so a NaN slope is simply never flagged as an outlier.
    """
    signals = np.ones((N_FRAMES, N_ROWS, N_REPS, N_COLS), dtype=np.float64)
    slopes = np.zeros((N_FRAMES, N_ROWS, N_COLS), dtype=np.float64)
    slopes[0, 0, 0] = np.nan
    slopes[1, 1, 1] = 100.0  # real outlier

    s = _from_array(signals, chunks=(N_FRAMES, N_ROWS, N_REPS, N_COLS))
    slopes_d = _from_array(slopes, chunks=(N_FRAMES, N_ROWS, N_COLS))

    out = tmp_path / "masked.zarr"
    result = mask_bad_slopes(slopes_d, s, slope_threshold=3.0)
    result.to_zarr(out, overwrite=True)  # type: ignore[reportUnknownMemberType]
    result_np = _read_zarr(out)

    # The real outlier is masked in all repetitions.
    assert np.isnan(result_np[1, 1, :, 1]).all()
    # The NaN-slope pixel is NOT masked as an outlier (stays 1.0 everywhere).
    assert not np.isnan(result_np[0, 0, :, 0]).any()
    assert (result_np[0, 0, :, 0] == 1.0).all()


def test_mask_bad_slopes_all_nan_slopes_returns_signals(tmp_path: Path) -> None:
    """With no finite slopes, masking is skipped and signals pass through unchanged."""
    signals = np.ones((N_FRAMES, N_ROWS, N_REPS, N_COLS), dtype=np.float64)
    slopes = np.full((N_FRAMES, N_ROWS, N_COLS), np.nan, dtype=np.float64)

    s = _from_array(signals, chunks=(N_FRAMES, N_ROWS, N_REPS, N_COLS))
    slopes_d = _from_array(slopes, chunks=(N_FRAMES, N_ROWS, N_COLS))

    out = tmp_path / "masked_all_nan.zarr"
    result = mask_bad_slopes(slopes_d, s, slope_threshold=3.0)
    result.to_zarr(out, overwrite=True)  # type: ignore[reportUnknownMemberType]
    result_np = _read_zarr(out)

    np.testing.assert_array_equal(result_np, signals)
