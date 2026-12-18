"""Tests for apantias.processing.reductions (apply_pixelwise + tile selection)."""

# dask.array.map_blocks is only partially typed by its stubs; relax unknown checks.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportPrivateUsage=false

from typing import Any

import dask.array as da
import numpy as np
import numpy.typing as npt
import pytest

from apantias.fitting import GMM_PARAM_SPEC, fit_to_pixel_params
from apantias.processing.reductions import apply_pixelwise, compute_tile_shape, tiles_for_workers


def _from_array(data: npt.NDArray[np.float64], chunks: tuple[int, ...]) -> da.Array:
    return da.from_array(data, chunks=chunks)  # type: ignore[reportArgumentType]


def test_apply_pixelwise() -> None:
    """apply_pixelwise processes each pixel's time series and returns shaped output."""
    n_frames, n_pixels = 4, 6  # 2x3 grid
    data: npt.NDArray[np.float64] = np.arange(n_frames * n_pixels, dtype=np.float64).reshape(n_frames, n_pixels)
    d = _from_array(data, chunks=(n_frames, n_pixels))

    def func(t: npt.NDArray[Any]) -> npt.NDArray[Any]:
        return np.array([t.max() - t.min(), np.mean(t)])  # 2 parameters per pixel

    result = apply_pixelwise(d, func, n_params=2, n_tiles=2)

    computed = result.compute()  # type: ignore[assignment]
    assert computed.shape == (n_pixels, 2)
    expected = np.empty((n_pixels, 2), dtype=np.float64)
    for p in range(n_pixels):
        series = data[:, p]
        expected[p, 0] = series.max() - series.min()
        expected[p, 1] = series.mean()
    np.testing.assert_allclose(computed, expected)  # type: ignore[call-overload]


def test_apply_pixelwise_3d_asymmetric() -> None:
    """apply_pixelwise handles 3D (frames, rows, cols) input with rows != cols."""
    n_frames, n_rows, n_cols = 5, 3, 4
    data: npt.NDArray[np.float64] = np.arange(n_frames * n_rows * n_cols, dtype=np.float64).reshape(
        n_frames, n_rows, n_cols
    )
    d = _from_array(data, chunks=(n_frames, n_rows, n_cols))

    def func(t: npt.NDArray[Any]) -> npt.NDArray[Any]:
        return np.array([t.mean(), t.std()])

    result = apply_pixelwise(d, func, n_params=2, n_tiles=4)

    computed = result.compute()  # type: ignore[assignment]
    assert computed.shape == (n_rows, n_cols, 2)
    expected = np.empty((n_rows, n_cols, 2), dtype=np.float64)
    for i in range(n_rows):
        for j in range(n_cols):
            expected[i, j, 0] = data[:, i, j].mean()
            expected[i, j, 1] = data[:, i, j].std()
    np.testing.assert_allclose(computed, expected)  # type: ignore[call-overload]


def _mean_only(t: npt.NDArray[Any]) -> npt.NDArray[Any]:
    return np.array([t.mean()])


def test_apply_pixelwise_rejects_zero_params() -> None:
    data: npt.NDArray[np.float64] = np.zeros((3, 4), dtype=np.float64)
    d = _from_array(data, chunks=(3, 4))
    with pytest.raises(ValueError, match="n_params must be >= 1"):
        apply_pixelwise(d, _mean_only, n_params=0)


def test_apply_pixelwise_rejects_bad_ndim() -> None:
    data: npt.NDArray[np.float64] = np.zeros((3, 4, 5, 6), dtype=np.float64)
    d = _from_array(data, chunks=(3, 4, 5, 6))
    with pytest.raises(ValueError, match="2D or 3D"):
        apply_pixelwise(d, _mean_only, n_params=1)


def test_apply_pixelwise_clamps_excess_tiles() -> None:
    """Asking for more tiles than pixels still produces a correct result."""
    data: npt.NDArray[np.float64] = np.arange(5 * 3 * 4, dtype=np.float64).reshape(5, 3, 4)
    d = _from_array(data, chunks=(5, 3, 4))
    result = apply_pixelwise(d, _mean_only, n_params=1, n_tiles=100)
    assert result.compute().shape == (3, 4, 1)  # type: ignore[assignment]


def test_compute_tile_shape_2d_exact() -> None:
    # 12 pixels, requesting 1 tile -> the whole 3x4 patch.
    assert compute_tile_shape((3, 4), 1) == (3, 4)
    # 12 pixels, requesting 2 tiles -> 1 x 2 patches.
    assert compute_tile_shape((3, 4), 2) == (3, 2)


def test_compute_tile_shape_1d() -> None:
    # Divisors of 10 are [1, 2, 5, 10]; for 3 target tiles 5 is closest.
    assert compute_tile_shape((10,), 3) == (5,)


def test_compute_tile_shape_clamps_to_pixel_count() -> None:
    # Asking for more tiles than pixels clamps to one tile per pixel.
    assert compute_tile_shape((2, 2), 100) == (1, 1)


def test_compute_tile_shape_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="n_tiles must be >= 1"):
        compute_tile_shape((3, 4), 0)
    with pytest.raises(ValueError, match="1D or 2D"):
        compute_tile_shape((2, 2, 2), 1)


def test_tiles_for_workers_four_per_worker() -> None:
    assert tiles_for_workers(1) == 4
    assert tiles_for_workers(8) == 32


def test_tiles_for_workers_respects_tasks_per_worker() -> None:
    assert tiles_for_workers(4, tasks_per_worker=2) == 8


def test_tiles_for_workers_clamps_to_at_least_one() -> None:
    assert tiles_for_workers(0) == 4  # clamps worker count to 1


def test_tiles_for_workers_rejects_zero_tasks_per_worker() -> None:
    with pytest.raises(ValueError, match="tasks_per_worker must be >= 1"):
        tiles_for_workers(4, tasks_per_worker=0)


def test_apply_pixelwise_failed_pixels_are_marked_unconverged() -> None:
    """All-NaN time series produce NaN parameters and converged=0.0."""
    data: npt.NDArray[np.float64] = np.full((10, 3, 4), np.nan, dtype=np.float64)
    d = _from_array(data, chunks=(10, 3, 4))
    result = apply_pixelwise(
        d,
        fit_to_pixel_params,
        n_params=GMM_PARAM_SPEC.n_params,
        n_tiles=1,
    )
    computed = result.compute()  # type: ignore[assignment]
    assert computed.shape == (3, 4, GMM_PARAM_SPEC.n_params)
    assert np.all(np.isnan(computed[..., :-1]))  # type: ignore[call-overload]
    assert np.all(computed[..., -1] == 0.0)  # type: ignore[call-overload]


def test_apply_pixelwise_forwards_func_args_and_kwargs() -> None:
    """Extra positional and keyword arguments are forwarded to the per-pixel function."""
    n_frames, n_pixels = 4, 6
    data: npt.NDArray[np.float64] = np.arange(n_frames * n_pixels, dtype=np.float64).reshape(n_frames, n_pixels)
    d = _from_array(data, chunks=(n_frames, n_pixels))

    def func(t: npt.NDArray[Any], scale: float, *, offset: float = 0.0) -> npt.NDArray[Any]:
        return np.array([t.mean() * scale + offset, t.std()])

    result = apply_pixelwise(
        d,
        func,
        n_params=2,
        n_tiles=2,
        func_args=(2.0,),
        func_kwargs={"offset": 10.0},
    )

    computed = result.compute()  # type: ignore[assignment]
    assert computed.shape == (n_pixels, 2)
    expected = np.empty((n_pixels, 2), dtype=np.float64)
    for p in range(n_pixels):
        series = data[:, p]
        expected[p, 0] = series.mean() * 2.0 + 10.0
        expected[p, 1] = series.std()
    np.testing.assert_allclose(computed, expected)  # type: ignore[call-overload]
