"""Declarative pipeline declarations for the standard analysis.

Each pipeline stage is fully self-contained and uniform:

- ``inputs``: names of the upstream stage outputs this stage depends on,
- ``compute_fn``: a callable ``(inputs: dict[str, da.Array]) -> da.Array`` that
  builds the (lazy) computation from its inputs; source stages receive ``{}``,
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
result so every pixel lives in a single chunk. Memory is bounded by the chunk
size: workers process one chunk at a time and nothing is kept in worker memory.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import dask.array as da
import numpy as np
import zarr

from apantias.fitting import GMM_PARAM_SPEC, fit_to_pixel_params
from apantias.processing import apply_pixelwise, stats, tiles_for_workers
from apantias.storage.outputs import ARCHIVE

if TYPE_CHECKING:
    from dask.distributed import Client, LocalCluster

    from apantias.settings import AppSettings
    from apantias.storage.outputs import Pipeline

_logger = logging.getLogger(__name__)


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

    compute_fn: Callable[[dict[str, da.Array]], da.Array]
    """Function that maps the loaded inputs to the (lazy) output array.

    Always called with exactly one argument: a mapping from each name declared
    in :attr:`inputs` to the corresponding Dask array loaded from Zarr. Source
    stages receive an empty mapping.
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


class StandardPipeline:
    """Runs the standard analysis pipeline.

    Each pipeline stage is declared once, fully specified, and executed
    independently. No intermediate persistence - everything goes to Zarr.

    Args:
        config: Validated AppSettings with analysis parameters.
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
        # The client the pipeline is currently executing on (provided or internal).
        self._active_client: Client | None = None

    def run(self) -> list[str]:
        """Run all pipeline stages and return list of archived stage names."""
        from apantias.runtime.cluster import init as _init_cluster
        from apantias.storage.hdf5 import write_analysis_outputs_to_h5

        # Handle cluster setup/teardown
        if self._provided_client is None:
            self._internal_client, self._internal_cluster = _init_cluster(
                self.config.runtime.dask_temp,
                min_worker_memory_mb=self.config.runtime.min_worker_memory_mb,
                dashboard=self.config.runtime.dask_dashboard,
            )
            client: Client = self._internal_client  # type: ignore[assignment]
        else:
            client = self._provided_client

        self._active_client = client

        try:
            stages = self._declare_stages()
            self._validate_stages(stages)
            archived = [s.name for s in stages if s.is_archived]

            t0 = time.perf_counter()
            _logger.info("Executing pipeline stages: %s", [s.name for s in stages])
            self._execute_pipeline(stages, client)  # type: ignore[arg-type]
            _logger.info("Pipeline finished in %.2fs", time.perf_counter() - t0)

            # Archive tagged outputs to HDF5
            t0 = time.perf_counter()
            _logger.info("Archiving stages: %s", archived)
            write_analysis_outputs_to_h5(
                self._to_pipeline_registry(stages),
                Path(self.config.analysis.h5_archive),
                config=self.config,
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
        """Declare all pipeline stages in dependency order."""
        from apantias.storage.zarr import h5_to_dask

        h5_file = Path(self.config.analysis.h5_file)
        frame = self.config.frame
        analysis = self.config.analysis

        # Order matters: dependencies must be declared before dependents.
        stages: list[PipelineStage] = [
            # Raw HDF5 -> frame-chunked Zarr (source stage).
            PipelineStage(
                name="raw_framewise",
                output_name="raw_framewise",
                inputs=[],
                compute_fn=lambda _inputs: h5_to_dask(h5_file, frame, analysis),
                description="Raw detector frames converted from HDF5 to frame-chunked Zarr",
                is_archived=False,
            ),
            # Frame-chunked -> pixel-chunked Zarr.
            PipelineStage(
                name="raw_pixelwise",
                output_name="raw_pixelwise",
                inputs=["raw_framewise"],
                compute_fn=lambda inputs: inputs["raw_framewise"].rechunk((-1, 1, -1, 1)),  # type: ignore[reportArgumentType]
                description="Raw frames rechunked to one pixel per chunk (all frames and repetitions)",
                is_archived=False,
            ),
            # Pixel-wise median (from pixel-chunked data).
            PipelineStage(
                name="median",
                output_name="median",
                inputs=["raw_pixelwise"],
                compute_fn=lambda inputs: stats.compute_median(inputs["raw_pixelwise"]),
                description="Pixel-wise median across frames",
                is_archived=True,
            ),
            # Offset correction (frame-chunked).
            PipelineStage(
                name="offset_corr",
                output_name="offset_corr",
                inputs=["median", "raw_framewise"],
                compute_fn=lambda inputs: stats.compute_offset_corr(
                    inputs["raw_framewise"],
                    self._resolve_offset(inputs),
                ),
                description="Raw frames corrected by external offset or pixel median",
                is_archived=False,  # intermediate
            ),
            # Common mode correction (frame-chunked).
            PipelineStage(
                name="common_modes",
                output_name="common_modes",
                inputs=["offset_corr"],
                compute_fn=lambda inputs: stats.compute_common_modes(
                    inputs["offset_corr"],
                ),
                description="Common-mode signal per frame, row and repetition",
                is_archived=False,  # intermediate
            ),
            # Final signals (frame-chunked).
            PipelineStage(
                name="signals_corr",
                output_name="signals_corr",
                inputs=["offset_corr", "common_modes"],
                compute_fn=lambda inputs: stats.subtract(
                    inputs["offset_corr"],
                    inputs["common_modes"],
                ),
                description="Offset- and common-mode-corrected detector signal",
                is_archived=False,
            ),
            PipelineStage(
                name="slopes",
                output_name="slopes",
                inputs=["signals_corr"],
                compute_fn=lambda inputs: stats.compute_slopes(
                    inputs["signals_corr"],
                ),
                description="Linear slope of signal versus repetition index",
                is_archived=True,
            ),
            PipelineStage(
                name="signals_slope_corr",
                output_name="signals_slope_corr",
                inputs=["signals_corr", "slopes"],
                compute_fn=lambda inputs: stats.mask_bad_slopes(
                    inputs["slopes"],
                    inputs["signals_corr"],
                    self.config.analysis.slope_threshold,
                ),
                description="Mask repetitions whose pixel slopes are scaled-MAD outliers",
                is_archived=True,
            ),
            PipelineStage(
                name="signals",
                output_name="signals",
                inputs=["signals_slope_corr"],
                compute_fn=lambda inputs: stats.compute_signals_mean(
                    inputs["signals_slope_corr"],
                ),
                description="Mean across n_reps after slope outlier masking",
                is_archived=True,
            ),
            # Per-pixel fit of the averaged signal (reps are already collapsed).
            PipelineStage(
                name="pixel_fit",
                output_name="pixel_fit",
                inputs=["signals"],
                compute_fn=lambda inputs: apply_pixelwise(
                    inputs["signals"],
                    fit_to_pixel_params,
                    n_params=GMM_PARAM_SPEC.n_params,
                    n_tiles=self._fit_n_tiles(),
                ),
                description="Per-pixel 3-Gaussian-mixture fit of the averaged signal",
                is_archived=True,
                attrs=GMM_PARAM_SPEC.to_attrs(),
            ),
        ]

        return stages

    def _fit_n_tiles(self) -> int:
        """Spatial tile count for the per-pixel fit: ~4 tasks per Dask worker.

        Reads the worker count from the active client so the fit is split into
        enough tiles to keep every worker busy without over-fragmenting the work.
        Falls back to a single worker when no client is connected (e.g. when the
        stages are declared for inspection without running).
        """
        n_workers = 1
        if self._active_client is not None:
            workers = cast("dict[str, Any]", self._active_client.scheduler_info()["workers"])
            n_workers = len(workers)
        return tiles_for_workers(n_workers)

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

    def _execute_pipeline(self, stages: list[PipelineStage], client: Client) -> None:
        """Execute all pipeline stages in dependency order."""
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

            # Build the (lazy) computation for this stage
            result = stage.compute_fn(inputs)

            output_path = self.paths.temp_root / stage.output_name
            output_paths[stage.output_name] = output_path

            # Write to Zarr (uses the provided Dask client)
            _logger.info("Writing %s to %s", stage.name, output_path)

            t0 = time.perf_counter()
            self._write_to_zarr(result, output_path, client)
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

    def _load_offset(self) -> da.Array:
        """Load external offset if configured, otherwise return zeros.

        Offset has shape (n_rows, n_cols) to broadcast with the 4D data array
        of shape (n_frames, n_rows, n_reps, n_cols).
        """
        from apantias.storage.hdf5 import split_h5_dataset_path

        ext = self.config.analysis.ext_offset
        if ext is None or str(ext) == "None":
            return da.zeros(  # type: ignore[reportUnknownVariableType]
                (self.config.frame.n_rows, self.config.frame.n_cols),
                chunks=-1,
                dtype=np.float64,
            )

        # Check if it's an HDF5 reference or Zarr path
        h5_ref = split_h5_dataset_path(ext)
        if h5_ref is not None:
            # HDF5 file: load as dask array (small, so eager reading is fine)
            from apantias.storage.hdf5 import load_h5_dataset

            file_path, dataset_name = h5_ref
            return load_h5_dataset(file_path, dataset_name)
        else:
            # Zarr path
            return da.from_zarr(ext)  # type: ignore[reportUnknownVariableType]

    def _resolve_offset(self, inputs: dict[str, da.Array]) -> da.Array:
        """Return external offset if configured, otherwise return the median.

        Args:
            inputs: Dictionary of upstream stage outputs, must contain 'median'.

        Returns:
            Offset array with shape (n_rows, n_cols) or (n_rows, n_reps, n_cols).
            If ext_offset is configured, load it and return. Otherwise return the
            computed median from inputs.
        """
        ext = self.config.analysis.ext_offset
        if ext is not None and str(ext) != "None":
            # Load external offset
            return self._load_offset()
        # No external offset: use the median
        return inputs["median"]

    def _to_pipeline_registry(self, stages: list[PipelineStage]) -> Pipeline:
        """Convert stages to Pipeline registry for archiving."""
        from apantias.storage.outputs import Pipeline

        p = Pipeline(self.config.analysis)
        for stage in stages:
            arr = da.from_zarr(self.paths.temp_root / stage.output_name)  # type: ignore[reportUnknownVariableType]
            p.declare(
                name=stage.output_name,
                array=arr,
                description=stage.description,
                tags=[ARCHIVE] if stage.is_archived else [],
                attrs=stage.attrs,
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
