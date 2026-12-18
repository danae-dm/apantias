"""Factory helpers for constructing pixel-wise fit pipeline stages.

A new fit algorithm should expose:

1. a per-pixel function ``fit_fn(series, *args, **kwargs) -> (n_params,)``,
2. a :class:`~apantias.fitting.ParamSpec` describing the parameter order,

and then be registered in a pipeline with a single call to
:func:`make_pixel_fit_stage`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import dask.array as da
import numpy.typing as npt

from apantias.fitting import ParamSpec
from apantias.processing import apply_pixelwise

if TYPE_CHECKING:
    from apantias.pipelines.standard import PipelineStage, StageContext


def make_pixel_fit_stage(
    name: str,
    fit_fn: Callable[..., npt.NDArray[Any]],
    param_spec: ParamSpec,
    *,
    input_name: str = "signals",
    description: str | None = None,
    is_archived: bool = True,
    archive_chunks: tuple[int, ...] | None = None,
    func_args: tuple[Any, ...] = (),
    func_kwargs: dict[str, Any] | None = None,
) -> PipelineStage:
    """Return a :class:`PipelineStage` that applies ``fit_fn`` pixel-wise.

    The returned stage consumes the upstream output ``input_name`` (by default the
    averaged ``signals`` array of shape ``(n_frames, n_rows, n_cols)``) and emits a
    stacked parameter array of shape ``(n_rows, n_cols, n_params)``. Parameter
    labels from ``param_spec`` are attached as stage attributes so they propagate
    to both the temporary Zarr store and the final HDF5 archive.

    Args:
        name: Stage name and output dataset name.
        fit_fn: Function ``(series, *func_args, **func_kwargs) -> (n_params,)``
            applied to each pixel's time series.
        param_spec: Ordered labels/descriptions for the trailing parameter axis.
        input_name: Upstream output this stage reads from.
        description: Human-readable description;
            defaults to ``"Per-pixel {name} fit"``.
        is_archived: Whether the output is copied to the HDF5 archive.
        archive_chunks: Optional chunk shape for the HDF5 archive.
        func_args: Extra positional arguments forwarded to ``fit_fn``.
        func_kwargs: Extra keyword arguments forwarded to ``fit_fn``.

    Returns:
        A fully configured fit stage ready to be added to a pipeline.
    """
    from apantias.pipelines.standard import PipelineStage

    def _compute(inputs: dict[str, da.Array], ctx: StageContext) -> da.Array:
        return apply_pixelwise(
            inputs[input_name],
            fit_fn,
            n_params=param_spec.n_params,
            n_tiles=ctx.fit_n_tiles(),
            func_args=func_args,
            func_kwargs=func_kwargs,
        )

    return PipelineStage(
        name=name,
        output_name=name,
        inputs=[input_name],
        compute_fn=_compute,
        description=description or f"Per-pixel {name} fit",
        is_archived=is_archived,
        attrs=param_spec.to_attrs(),
        archive_chunks=archive_chunks,
    )
