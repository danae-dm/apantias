"""Statistical and generic reductions on Dask arrays."""

from .reductions import apply_pixelwise, compute_tile_shape, tiles_for_workers
from .stats import (
    compute_common_modes,
    compute_median,
    compute_offset_corr,
    compute_signals_mean,
    compute_slopes,
    subtract,
)

__all__ = [
    "apply_pixelwise",
    "compute_common_modes",
    "compute_median",
    "compute_offset_corr",
    "compute_signals_mean",
    "compute_slopes",
    "compute_tile_shape",
    "subtract",
    "tiles_for_workers",
]
