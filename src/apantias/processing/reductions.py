"""Generic Dask array reductions."""

# dask.array.map_blocks is only partially typed by its stubs; the runtime contract
# is a dask Array, so strict unknown-type checks are relaxed here.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

import math
from collections.abc import Callable
from typing import Any

import dask.array as da
import numpy as np
import numpy.typing as npt


def _divisors(n: int) -> list[int]:
    """Return sorted divisors of ``n``."""
    divs: set[int] = set()
    for i in range(1, int(math.sqrt(n)) + 1):
        if n % i == 0:
            divs.add(i)
            divs.add(n // i)
    return sorted(divs)


def compute_tile_shape(spatial_shape: tuple[int, ...], n_tiles: int) -> tuple[int, ...]:
    """Return a tile shape that yields approximately ``n_tiles`` spatial tiles.

    This is the tile shape :func:`apply_pixelwise` will use for the given
    ``spatial_shape``/``n_tiles``. Callers that want to pre-chunk their input so
    that :func:`apply_pixelwise` reads each tile from disk without any Dask
    rechunk can compute the same shape here and rechunk to
    ``(n_frames, *compute_tile_shape(spatial_shape, n_tiles))`` first.

    The returned tile shape divides ``spatial_shape`` exactly. The search prefers
    a total tile count close to ``n_tiles`` and, secondarily, tiles whose aspect
    ratio is close to that of the spatial array.

    Parameters
    ----------
    spatial_shape:
        Shape of the spatial axes (excluding the frame axis).
    n_tiles:
        Target number of spatial tiles.

    Returns
    -------
    tuple[int, ...]
        Tile shape with the same length as ``spatial_shape``.
    """
    n_spatial = int(np.prod(spatial_shape))
    if n_tiles < 1:
        raise ValueError("n_tiles must be >= 1")
    if n_tiles > n_spatial:
        n_tiles = n_spatial

    if len(spatial_shape) == 1:
        target = n_spatial / n_tiles
        return (min(_divisors(n_spatial), key=lambda d: abs(math.log(d / target))),)

    if len(spatial_shape) == 2:
        n_rows, n_cols = spatial_shape
        best: tuple[int, int] | None = None
        best_score = float("inf")
        target_area = n_spatial / n_tiles

        for ty in _divisors(n_rows):
            for tx in _divisors(n_cols):
                actual_tiles = (n_rows // ty) * (n_cols // tx)
                if actual_tiles == 0:
                    continue
                score = abs(actual_tiles - n_tiles) / n_tiles
                score += 0.1 * abs(math.log((ty * tx) / target_area))
                if score < best_score:
                    best_score = score
                    best = (ty, tx)
        if best is None:
            raise ValueError(f"Could not find a tile shape for {spatial_shape}")
        return best

    raise ValueError(f"apply_pixelwise supports 1D or 2D spatial shapes, got {spatial_shape}")


def tiles_for_workers(n_workers: int, *, tasks_per_worker: int = 4) -> int:
    """Return a spatial tile count giving roughly ``tasks_per_worker`` tasks per worker.

    Use this to size the ``n_tiles`` argument of :func:`apply_pixelwise` from the
    number of available Dask workers: aiming for a small multiple of the worker
    count keeps every worker busy (good load balancing for uneven per-task cost)
    without spawning an excessive number of tiny tasks. The requested count is
    clamped by :func:`apply_pixelwise` to at most one tile per pixel.

    Parameters
    ----------
    n_workers:
        Number of Dask workers (execution slots) available.
    tasks_per_worker:
        Target number of tiles (tasks) per worker. Defaults to 4.

    Returns
    -------
    int
        Target tile count, always >= 1.
    """
    if tasks_per_worker < 1:
        raise ValueError("tasks_per_worker must be >= 1")
    return max(1, tasks_per_worker * max(1, n_workers))


def apply_pixelwise(
    data: da.Array,
    func: Callable[..., npt.NDArray[Any]],
    n_params: int,
    *,
    n_tiles: int = 1,
    func_args: tuple[Any, ...] = (),
    func_kwargs: dict[str, Any] | None = None,
) -> da.Array:
    """Apply ``func`` to each pixel's time series.

    Parameters
    ----------
    data:
        2D array of shape ``(n_frames, n_pixels)`` or 3D array of shape
        ``(n_frames, n_rows, n_cols)``.
    func:
        Function that takes a 1D time series of shape ``(n_frames,)`` followed by
        ``*func_args`` and ``**func_kwargs``, and returns a 1D array of shape
        ``(n_params,)``.
    n_params:
        Number of scalar values returned by ``func`` for each pixel.
    n_tiles:
        Target number of spatial tiles (Dask tasks). The actual number may differ
        slightly when ``n_tiles`` does not factor cleanly into the spatial
        dimensions. ``n_tiles=1`` means one task processes all pixels.
    func_args:
        Extra positional arguments forwarded to ``func`` after the time series.
    func_kwargs:
        Extra keyword arguments forwarded to ``func``.

    Returns
    -------
    da.Array
        2D input -> shape ``(n_pixels, n_params)``.
        3D input -> shape ``(n_rows, n_cols, n_params)``.
    """
    if n_params < 1:
        raise ValueError("n_params must be >= 1")

    ndim = len(data.shape)
    if ndim not in (2, 3):
        raise ValueError(f"Input must be 2D or 3D, got {ndim}D")

    n_frames = int(data.shape[0])
    spatial_shape = tuple(int(s) for s in data.shape[1:])
    tile_shape = compute_tile_shape(spatial_shape, n_tiles)

    rechunked = data.rechunk((n_frames, *tile_shape))  # type: ignore[reportArgumentType]

    extra_kwargs = func_kwargs or {}

    def _apply_to_block(block: npt.NDArray[Any], *args: Any, **kwargs: Any) -> npt.NDArray[Any]:
        block_spatial = block.shape[1:]
        out = np.empty((*block_spatial, n_params), dtype=np.float64)
        for idx in np.ndindex(*block_spatial):
            series = block[(slice(None), *idx)]
            out[idx] = np.asarray(func(series, *args, **kwargs))
        return out

    return da.map_blocks(  # type: ignore[reportUnknownMemberType]
        _apply_to_block,
        rechunked,
        *func_args,
        chunks=(*tile_shape, n_params),
        drop_axis=0,
        new_axis=len(spatial_shape),
        dtype=np.float64,
        **extra_kwargs,
    )


__all__: list[str] = ["apply_pixelwise", "compute_tile_shape", "tiles_for_workers"]
