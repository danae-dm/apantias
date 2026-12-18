"""Declarative pipeline declarations for the standard analysis.

Each pipeline stage is fully self-contained and uniform:

- ``inputs``: names of the upstream stage outputs this stage depends on,
- ``compute_fn``: a callable ``(inputs, ctx) -> da.Array`` that builds the
  (lazy) computation from its inputs; source stages receive ``{}``. All
  runtime information (the validated, enriched settings and the active Dask
  client) is passed explicitly through the :class:`StageContext` — stages
  never close over the pipeline instance or global scheduler state,
- ``output_name``: the Zarr dataset the result is written to,
- ``description``: metadata written to the archive,
- ``is_archived``: whether the output is copied to the final HDF5 archive.

The pipeline runs stages in declaration (dependency) order. Each stage:

1. loads its inputs from their Zarr paths,
2. builds the computation graph,
3. materialises the result to its Zarr path with ``da.to_zarr``,
4. exposes that output to downstream stages.

The raw conversion is expressed as stages too: ``raw_framewise`` performs the
HDF5 -> (frame-chunked) Zarr conversion and ``raw_pixelwise`` rechunks the
result so every pixel lives in a single chunk. Distributed stages are
bounded by the chunk size: workers process one chunk at a time. The
slope-masking stage is the one deliberate exception: it computes the (much
smaller) slope statistics eagerly in the driver to avoid a Dask shuffle,
running on the pipeline's own client via ``Client.as_current``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import dask.array as da
import zarr

from apantias.fitting import GMM_PARAM_SPEC, fit_to_pixel_params
from apantias.pipelines.fit_stages import make_pixel_fit_stage
from apantias.processing import stats, tiles_for_workers
from apantias.storage.outputs import ARCHIVE

if TYPE_CHECKING:
    from dask.distributed import Client, LocalCluster

    from apantias.settings import AppSettings
    from apantias.storage.outputs import Pipeline

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StageContext:
    """Runtime context passed to every stage's compute function.

    Stages receive all runtime information — the validated and
    preflight-enriched settings plus the active Dask client — explicitly
    through this context. Compute functions never close over the pipeline
    instance or over ambient scheduler state, so a declared pipeline executes
    identically no matter where it was declared (``summary()`` vs ``run()``).
    """

    config: AppSettings
    client: Client

    def fit_n_tiles(self) -> int:
        """Spatial tile count for per-pixel fits: ~4 tiles per Dask worker."""
        workers = cast("dict[str, Any]", self.client.scheduler_info()["workers"])
        return tiles_for_workers(len(workers))


def _load_offset(ext: Path) -> da.Array:
    """Load an external offset from an HDF5 dataset reference or Zarr path.

    ``ext`` must be a concrete path; the ``ext_offset is None`` case is handled
    by the caller (``_resolve_offset``), which falls back to the pixel median.
    """
    from apantias.storage.hdf5 import load_h5_dataset, split_h5_dataset_path

    h5_ref = split_h5_dataset_path(ext)
    if h5_ref is not None:
        # HDF5 file: load as dask array (small, so eager reading is fine)
        file_path, dataset_name = h5_ref
        return load_h5_dataset(file_path, dataset_name)
    # Zarr path
    return da.from_zarr(ext)  # type: ignore[reportUnknownVariableType]


def _resolve_offset(inputs: dict[str, da.Array], ctx: StageContext) -> da.Array:
    """Return the external offset if configured, otherwise the median.

    Without ``ext_offset`` the per-pixel median of shape
    ``(n_rows, n_reps, n_cols)`` is used; a configured external offset may be
    ``(n_rows, n_cols)`` or ``(n_rows, n_reps, n_cols)`` (preflight validates
    the shape against the *selected* repetitions).
    """
    ext = ctx.config.analysis.ext_offset
    if ext is None:
        return inputs["median"]
    return _load_offset(ext)


def _compute_raw_framewise(inputs: dict[str, da.Array], ctx: StageContext) -> da.Array:
    from apantias.storage.zarr import h5_to_dask

    return h5_to_dask(ctx.config.analysis.h5_file, ctx.config.frame, ctx.config.analysis)


def _compute_raw_pixelwise(inputs: dict[str, da.Array], ctx: StageContext) -> da.Array:
    return inputs["raw_framewise"].rechunk((-1, 1, -1, 1))  # type: ignore[reportArgumentType]


def _compute_median(inputs: dict[str, da.Array], ctx: StageContext) -> da.Array:
    return stats.compute_median(inputs["raw_pixelwise"])


def _compute_offset_corr(inputs: dict[str, da.Array], ctx: StageContext) -> da.Array:
    return stats.compute_offset_corr(inputs["raw_framewise"], _resolve_offset(inputs, ctx))


def _compute_common_modes(inputs: dict[str, da.Array], ctx: StageContext) -> da.Array:
    return stats.compute_common_modes(inputs["offset_corr"])


def _compute_signals_corr(inputs: dict[str, da.Array], ctx: StageContext) -> da.Array:
    return stats.subtract(inputs["offset_corr"], inputs["common_modes"])


def _compute_slopes(inputs: dict[str, da.Array], ctx: StageContext) -> da.Array:
    nreps_range = ctx.config.analysis.nreps_range
    return stats.compute_slopes(
        inputs["signals_corr"],
        rep_start=nreps_range.start,
        rep_step=nreps_range.step,
    )


def _compute_signals_slope_corr(inputs: dict[str, da.Array], ctx: StageContext) -> da.Array:
    return stats.mask_bad_slopes(
        inputs["slopes"],
        inputs["signals_corr"],
        ctx.config.analysis.slope_threshold,
    )


def _compute_signals(inputs: dict[str, da.Array], ctx: StageContext) -> da.Array:
    return stats.compute_signals_mean(inputs["signals_slope_corr"])


@dataclass
class PipelineStage:
    """A single stage in the analysis pipeline.

    Each stage is self-contained: it declares what inputs it needs,
    how to compute its output, and where to write the result.
    """

    name: str
    """Unique identifier for this stage."""

    inputs: list[str]
    """Names of upstream outputs this stage depends on."""

    compute_fn: Callable[[dict[str, da.Array], StageContext], da.Array]
    """Function that maps the loaded inputs to the (lazy) output array.

    Always called with exactly two arguments: a mapping from each name declared
    in :attr:`inputs` to the corresponding Dask array loaded from Zarr, and the
    runtime :class:`StageContext` (validated settings + active Dask client).
    Source stages receive an empty mapping.
    """

    description: str
    """Human-readable description written as metadata to the archive."""

    output_name: str
    """Name of the output dataset produced by this stage.

    This is the name used when writing the result to the temporary Zarr store
    and the name downstream stages reference in ``inputs``.
    """

    is_archived: bool = False
    """If True, this output will be copied to the HDF5 archive."""

    attrs: dict[str, Any] = field(default_factory=dict[str, Any])
    """Extra dataset metadata written to both the Zarr array and the HDF5 archive.

    Fits use this to attach a :class:`~apantias.fitting.ParamSpec`'s labels
    (e.g. ``param_names``) so every output parameter is self-describing.
    """

    archive_chunks: tuple[int, ...] | None = None
    """Optional chunk shape for the HDF5 archive.

    If ``None``, :func:`~apantias.storage.hdf5.write_analysis_outputs_to_h5`
    computes a chunk shape automatically. Use this for outputs whose first axis
    is not a frame axis.
    """


class StandardPipeline:
    """Runs the standard analysis pipeline.

    Each pipeline stage is declared once, fully specified, and executed
    independently. No intermediate persistence - everything goes to Zarr.

    Args:
        config: AppSettings with analysis parameters. It does not need to be
            preflight-enriched: ``run()`` validates it with
            :class:`~apantias.preflight.PreflightValidator` and drives the run
            with the enriched copy (inferred frame dimensions, resolved range
            stops). ``summary()`` uses the config as given, for display only.
        client: Optional Dask client. If provided, the pipeline runs on this
                distributed cluster. If not provided, a local cluster is
                created and cleaned up internally.
    """

    def __init__(self, config: AppSettings, client: Client | None = None) -> None:
        from apantias.storage.paths import AnalysisPaths

        self.config = config
        self.paths = AnalysisPaths.from_settings(self.config.analysis)
        self._provided_client: Client | None = client
        self._internal_client: Client | None = None
        self._internal_cluster: LocalCluster | None = None

    def run(self) -> list[str]:
        """Run all pipeline stages and return list of archived stage names.

        The configuration and input HDF5 file are validated with
        :class:`~apantias.preflight.PreflightValidator` before any heavy
        resources are started, and the enriched settings (inferred frame
        dimensions, resolved range stops) drive the run. A direct ``run()`` is
        therefore equivalent to running preflight manually first.
        """
        from apantias.preflight import PreflightValidator
        from apantias.runtime.cluster import init as _init_cluster
        from apantias.storage.hdf5 import write_analysis_outputs_to_h5

        # Validate config + input file; enrich frame settings and range stops.
        config = PreflightValidator(self.config).validate(quiet=True)

        # Handle cluster setup/teardown
        if self._provided_client is None:
            self._internal_client, self._internal_cluster = _init_cluster(
                config.runtime.dask_temp,
                min_worker_memory_mb=config.runtime.min_worker_memory_mb,
                dashboard=config.runtime.dask_dashboard,
                use_nanny=config.runtime.dask_nanny,
            )
            client: Client = self._internal_client  # type: ignore[assignment]
        else:
            client = self._provided_client

        try:
            stages = self._declare_stages()
            self._validate_stages(stages)
            archived = [s.name for s in stages if s.is_archived]

            ctx = StageContext(config=config, client=client)
            t0 = time.perf_counter()
            _logger.info("Executing pipeline stages: %s", [s.name for s in stages])
            self._execute_pipeline(stages, ctx)
            _logger.info("Pipeline finished in %.2fs", time.perf_counter() - t0)

            # Archive tagged outputs to HDF5
            t0 = time.perf_counter()
            _logger.info("Archiving stages: %s", archived)
            write_analysis_outputs_to_h5(
                self._to_pipeline_registry(stages, config),
                Path(config.analysis.h5_archive),
                config=config,
            )
            _logger.info("Archive finished in %.2fs", time.perf_counter() - t0)

            return archived
        finally:
            self._cleanup()
            if self._internal_client is not None:
                self._internal_client.close()  # type: ignore[func-returns-value]
            if self._internal_cluster is not None:
                self._internal_cluster.close()  # type: ignore[func-returns-value]

    def _cleanup(self) -> None:
        """Remove the temporary Zarr store after archiving, unless configured to keep it."""
        if self.config.analysis.keep_zarr_temp:
            _logger.info("Keeping temp store: %s", self.paths.temp_root)
            return

        path = self.paths.temp_root
        if path.is_dir():
            import shutil

            try:
                shutil.rmtree(path)
                _logger.info("Removed temp store: %s", path)
            except OSError as exc:
                _logger.warning("Failed to remove temp store %s: %s", path, exc)

    def _declare_stages(self) -> list[PipelineStage]:
        """Declare all pipeline stages in dependency order.

        The declaration is pure: it reads no live client or scheduler state.
        All runtime information reaches the compute functions through the
        :class:`StageContext` at execution time, so ``summary()`` and
        ``run()`` always declare identical stages.
        """
        # Order matters: dependencies must be declared before dependents.
        stages: list[PipelineStage] = [
            # Raw HDF5 -> frame-chunked Zarr (source stage).
            PipelineStage(
                name="raw_framewise",
                output_name="raw_framewise",
                inputs=[],
                compute_fn=_compute_raw_framewise,
                description="Raw detector frames converted from HDF5 to frame-chunked Zarr",
                is_archived=False,
            ),
            # Frame-chunked -> pixel-chunked Zarr.
            PipelineStage(
                name="raw_pixelwise",
                output_name="raw_pixelwise",
                inputs=["raw_framewise"],
                compute_fn=_compute_raw_pixelwise,
                description="Raw frames rechunked to one pixel per chunk (all frames and repetitions)",
                is_archived=False,
            ),
            # Pixel-wise median (from pixel-chunked data).
            PipelineStage(
                name="median",
                output_name="median",
                inputs=["raw_pixelwise"],
                compute_fn=_compute_median,
                description="Pixel-wise median across frames",
                is_archived=True,
            ),
            # Offset correction (frame-chunked).
            PipelineStage(
                name="offset_corr",
                output_name="offset_corr",
                inputs=["median", "raw_framewise"],
                compute_fn=_compute_offset_corr,
                description="Raw frames corrected by external offset or pixel median",
                is_archived=False,  # intermediate
            ),
            # Common mode correction (frame-chunked).
            PipelineStage(
                name="common_modes",
                output_name="common_modes",
                inputs=["offset_corr"],
                compute_fn=_compute_common_modes,
                description="Common-mode signal per frame, row and repetition",
                is_archived=False,  # intermediate
            ),
            # Final signals (frame-chunked).
            PipelineStage(
                name="signals_corr",
                output_name="signals_corr",
                inputs=["offset_corr", "common_modes"],
                compute_fn=_compute_signals_corr,
                description="Offset- and common-mode-corrected detector signal",
                is_archived=False,
            ),
            PipelineStage(
                name="slopes",
                output_name="slopes",
                inputs=["signals_corr"],
                compute_fn=_compute_slopes,
                description="Linear slope of signal versus repetition index",
                is_archived=True,
            ),
            PipelineStage(
                name="signals_slope_corr",
                output_name="signals_slope_corr",
                inputs=["signals_corr", "slopes"],
                compute_fn=_compute_signals_slope_corr,
                description="Mask repetitions whose pixel slopes are scaled-MAD outliers",
                is_archived=True,
            ),
            PipelineStage(
                name="signals",
                output_name="signals",
                inputs=["signals_slope_corr"],
                compute_fn=_compute_signals,
                description="Mean across n_reps after slope outlier masking",
                is_archived=True,
            ),
            # Per-pixel fit of the averaged signal (reps are already collapsed).
            make_pixel_fit_stage(
                "pixel_fit",
                fit_to_pixel_params,
                GMM_PARAM_SPEC,
                description="Per-pixel 3-Gaussian-mixture fit of the averaged signal",
            ),
        ]

        return stages

    @staticmethod
    def _validate_stages(stages: list[PipelineStage]) -> None:
        """Validate the declared pipeline before execution.

        Checks, in order, that:

        1. no two stages share an ``output_name``,
        2. the dependency graph is acyclic,
        3. every name in a stage's ``inputs`` is produced by an earlier stage.

        Raises
        ------
        ValueError
            With a descriptive message if any of the checks above fail.
        """
        # 1. Duplicate outputs.
        seen: set[str] = set()
        for stage in stages:
            if stage.output_name in seen:
                raise ValueError(f"duplicate output_name '{stage.output_name}' in stage '{stage.name}'")
            seen.add(stage.output_name)

        # 2. Cycle detection over the producer -> consumer graph.
        outputs = {s.output_name for s in stages}
        adjacency: dict[str, list[str]] = {name: [] for name in outputs}
        for stage in stages:
            for inp in stage.inputs:
                if inp in outputs:
                    adjacency[inp].append(stage.output_name)

        visiting: set[str] = set()
        visited: set[str] = set()

        def _visit(node: str, path: list[str]) -> None:
            if node in visited:
                return
            if node in visiting:
                cycle = " -> ".join([*path, node])
                raise ValueError(f"dependency cycle detected: {cycle}")
            visiting.add(node)
            for nxt in adjacency[node]:
                _visit(nxt, [*path, node])
            visiting.discard(node)
            visited.add(node)

        for name in outputs:
            _visit(name, [])

        # 3. Ordering: every input must be produced by an earlier stage.
        produced: set[str] = set()
        for stage in stages:
            for inp in stage.inputs:
                if inp not in produced:
                    raise ValueError(
                        f"stage '{stage.name}' depends on input '{inp}' which is not produced by an earlier stage"
                    )
            produced.add(stage.output_name)

    def _execute_pipeline(self, stages: list[PipelineStage], ctx: StageContext) -> None:
        """Execute all pipeline stages in dependency order on the context's client."""
        results: dict[str, da.Array] = {}  # Cache already-executed outputs
        output_paths: dict[str, Path] = {}  # output_name -> actual output path

        for stage in stages:
            _logger.info("Executing stage: %s", stage.name)

            # Load inputs from Zarr using the upstream output paths
            for inp in stage.inputs:
                if inp not in results:
                    input_path = output_paths[inp]
                    results[inp] = da.from_zarr(input_path)  # type: ignore[reportUnknownVariableType]

            # Get input arrays from cache (empty mapping for source stages)
            inputs = {inp: results[inp] for inp in stage.inputs}

            # Build the (lazy) computation for this stage. The client is bound
            # as current for the duration of the call so eager computes inside
            # a compute_fn (e.g. the slope statistics in mask_bad_slopes) run on
            # this pipeline's cluster instead of an arbitrary ambient scheduler.
            with ctx.client.as_current():
                result = stage.compute_fn(inputs, ctx)

            output_path = self.paths.temp_root / stage.output_name
            output_paths[stage.output_name] = output_path

            # Write to Zarr (uses the pipeline's Dask client)
            _logger.info("Writing %s to %s", stage.name, output_path)

            t0 = time.perf_counter()
            self._write_to_zarr(result, output_path, ctx.client)
            elapsed = time.perf_counter() - t0
            _logger.info('Stage "%s" finished in %.2fs', stage.name, elapsed)

            # Attach any extra metadata (e.g. fit parameter labels) so the temp
            # Zarr store is self-describing before it is archived to HDF5.
            if stage.attrs:
                zarr.open_array(str(output_path), mode="r+").attrs.update(stage.attrs)  # type: ignore[reportUnknownMemberType]

            # Cache for downstream stages
            results[stage.output_name] = da.from_zarr(output_path)  # type: ignore[reportUnknownVariableType]

    def _write_to_zarr(self, arr: da.Array, path: Path, client: Client) -> None:
        """Materialise a Dask array to a Zarr store using the provided client.

        ``da.to_zarr`` infers the store chunking from ``arr.chunks`` (including
        non-uniform chunks), so no manual ``zarr.open_array`` bookkeeping is
        needed. The passed client is bound as the active Dask scheduler for the
        duration of the write via ``Client.as_current``: Dask 2026.3's
        ``da.to_zarr`` has no ``compute_kwargs`` parameter, so binding the client
        is the supported way to direct the write to a specific cluster.
        """
        with client.as_current():
            da.to_zarr(arr, str(path), overwrite=True)  # type: ignore[reportUnknownMemberType]

    def _to_pipeline_registry(self, stages: list[PipelineStage], config: AppSettings) -> Pipeline:
        """Convert stages to Pipeline registry for archiving."""
        from apantias.storage.outputs import Pipeline

        p = Pipeline(config.analysis)
        for stage in stages:
            arr = da.from_zarr(self.paths.temp_root / stage.output_name)  # type: ignore[reportUnknownVariableType]
            p.declare(
                name=stage.output_name,
                array=arr,
                description=stage.description,
                tags=[ARCHIVE] if stage.is_archived else [],
                attrs=stage.attrs,
                archive_chunks=stage.archive_chunks,
            )
        return p

    def summary(self) -> str:
        """Return a human-readable summary of the declared stages.

        Lists every stage with its declared inputs and whether its output is
        copied to the final HDF5 archive. The archive annotation mirrors
        :meth:`apantias.storage.outputs.Pipeline.summary`.
        """
        lines = ["Standard pipeline:", "-" * 72]
        for stage in self._declare_stages():
            archive = "-> archive" if stage.is_archived else "[no archive]"
            inputs = ", ".join(stage.inputs) if stage.inputs else "(source)"
            lines.append(f"  {stage.name:<18} <- {inputs:<20} {archive}")
            lines.append(f"      {stage.description}")
        return "\n".join(lines)
