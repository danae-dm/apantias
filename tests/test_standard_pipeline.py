"""Tests for internal helpers of StandardPipeline."""

# Tests exercise package-internal helpers and Dask/Zarr's runtime API, which has
# incomplete stubs in strict mode. Relaxed per this module's header.
# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUnknownLambdaType=false

from collections.abc import Iterator
from pathlib import Path

import dask.array as da
import h5py  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
import numpy.typing as npt
import pytest
import zarr
from distributed import Client

from apantias.fitting import GMM_PARAM_SPEC, fit_to_pixel_params
from apantias.pipelines import StandardPipeline
from apantias.pipelines.standard import PipelineStage, StageContext, _load_offset, _resolve_offset
from apantias.processing import apply_pixelwise, stats
from apantias.settings import AnalysisSettings, AppSettings, FrameSettings

# Asymmetric geometry: all dimensions distinct.
N_FRAMES, N_ROWS, N_REPS, N_COLS = 2, 3, 2, 4


@pytest.fixture(scope="module")
def client() -> Iterator[Client]:
    """A lightweight in-process Dask client for the pipeline's Zarr writes."""
    with Client(processes=False, n_workers=1, threads_per_worker=2, dashboard_address=None) as c:
        yield c


def _config(tmp_path: Path, **analysis_kwargs: object) -> AppSettings:
    return AppSettings(
        frame=FrameSettings(n_frames=N_FRAMES, n_rows=N_ROWS, n_reps=N_REPS, n_cols=N_COLS),
        analysis=AnalysisSettings(zarr_temp=tmp_path / "temp.zarr", **analysis_kwargs),  # type: ignore[arg-type]
    )


def _stage(name: str, inputs: list[str], output_name: str | None = None) -> PipelineStage:
    """Build a no-op stage for validation tests (its ``compute_fn`` is never called)."""
    return PipelineStage(
        name=name,
        output_name=output_name or name,
        inputs=inputs,
        compute_fn=lambda _inputs, _ctx: da.zeros((1,), chunks=(1,)),
        description=name,
    )


def _make_mixture_pixel(n_frames: int, rng: np.random.Generator) -> npt.NDArray[np.float64]:
    """Return a 3-Gaussian mixture time series suitable for a single pixel."""
    components: npt.NDArray[np.int64] = rng.choice(3, size=n_frames, p=[0.3, 0.3, 0.4])
    locs = np.array([-2.0, 0.0, 2.0])
    return rng.normal(locs[components], 0.5).astype(np.float64)


def _ctx(pipeline: StandardPipeline, client: Client) -> StageContext:
    """Build the runtime stage context for the pipeline's own config."""
    return StageContext(config=pipeline.config, client=client)


def test_load_offset_from_hdf5(tmp_path: Path) -> None:
    ext = tmp_path / "ext_offset.h5"
    data = np.arange(N_ROWS * N_COLS, dtype="float64").reshape(N_ROWS, N_COLS)
    with h5py.File(ext, "w") as f:
        f.create_dataset("offset", data=data)

    offset = _load_offset(Path(f"{ext}/offset"))
    np.testing.assert_array_equal(np.asarray(offset.compute()), data)


def test_load_offset_from_zarr(tmp_path: Path) -> None:
    ext = tmp_path / "ext_offset.zarr"
    data = np.arange(N_ROWS * N_COLS, dtype="float64").reshape(N_ROWS, N_COLS)
    zarr.open_array(str(ext), mode="w", shape=data.shape, chunks=data.shape, dtype="float64", zarr_format=3)[:] = data

    offset = _load_offset(ext)
    np.testing.assert_array_equal(np.asarray(offset.compute()), data)


def test_resolve_offset_uses_median_without_external(tmp_path: Path, client: Client) -> None:
    pipeline = StandardPipeline(_config(tmp_path))
    median = da.from_array(np.ones((N_ROWS, N_REPS, N_COLS)), chunks=(N_ROWS, N_REPS, N_COLS))  # type: ignore[reportArgumentType]
    assert _resolve_offset({"median": median}, _ctx(pipeline, client)) is median


def test_resolve_offset_uses_external(tmp_path: Path, client: Client) -> None:
    ext = tmp_path / "ext_offset.zarr"
    zarr.open_array(str(ext), mode="w", shape=(N_ROWS, N_COLS), chunks=(N_ROWS, N_COLS), dtype="float64", zarr_format=3)
    pipeline = StandardPipeline(_config(tmp_path, ext_offset=ext))
    median = da.from_array(np.ones((N_ROWS, N_REPS, N_COLS)), chunks=(N_ROWS, N_REPS, N_COLS))  # type: ignore[reportArgumentType]
    result = _resolve_offset({"median": median}, _ctx(pipeline, client))
    assert result.shape == (N_ROWS, N_COLS)


def test_stage_context_fit_n_tiles_scales_with_workers(client: Client) -> None:
    """The fit tile count is derived from the context's live client (4 tiles/worker)."""
    ctx = StageContext(config=AppSettings(), client=client)
    n_workers = len(client.scheduler_info()["workers"])
    assert ctx.fit_n_tiles() == 4 * max(1, n_workers)


def test_declare_stages_names_and_archive_flags(tmp_path: Path) -> None:
    stages = StandardPipeline(_config(tmp_path))._declare_stages()
    assert [s.name for s in stages] == [
        "raw_framewise",
        "raw_pixelwise",
        "median",
        "offset_corr",
        "common_modes",
        "signals_corr",
        "slopes",
        "signals_slope_corr",
        "signals",
        "pixel_fit",
    ]
    assert {s.name for s in stages if s.is_archived} == {
        "median",
        "slopes",
        "signals_slope_corr",
        "signals",
        "pixel_fit",
    }


def test_declare_stages_pixel_fit_consumes_signals(tmp_path: Path) -> None:
    """The single fit stage reads the averaged signals directly."""
    by_name = {s.name: s for s in StandardPipeline(_config(tmp_path))._declare_stages()}
    assert by_name["pixel_fit"].inputs == ["signals"]
    assert by_name["pixel_fit"].is_archived is True
    assert by_name["pixel_fit"].attrs["param_names"] == [
        "w1",
        "w2",
        "w3",
        "mu1",
        "mu2",
        "mu3",
        "sigma",
        "converged",
    ]


def test_declare_stages_declares_raw_dependencies(tmp_path: Path) -> None:
    """median consumes raw_pixelwise; offset_corr consumes median and raw_framewise."""
    by_name = {s.name: s for s in StandardPipeline(_config(tmp_path))._declare_stages()}
    assert by_name["raw_framewise"].inputs == []
    assert by_name["raw_pixelwise"].inputs == ["raw_framewise"]
    assert by_name["median"].inputs == ["raw_pixelwise"]
    assert by_name["offset_corr"].inputs == ["median", "raw_framewise"]


def test_validate_stages_accepts_declared_pipeline(tmp_path: Path) -> None:
    stages = StandardPipeline(_config(tmp_path))._declare_stages()
    StandardPipeline._validate_stages(stages)  # must not raise


def test_validate_stages_rejects_duplicate_output() -> None:
    stages = [_stage("a", []), _stage("b", [], output_name="a")]
    with pytest.raises(ValueError, match="duplicate output_name"):
        StandardPipeline._validate_stages(stages)


def test_validate_stages_rejects_forward_reference() -> None:
    stages = [_stage("a", ["b"]), _stage("b", [])]
    with pytest.raises(ValueError, match="not produced by an earlier stage"):
        StandardPipeline._validate_stages(stages)


def test_validate_stages_rejects_cycle() -> None:
    stages = [_stage("a", ["b"]), _stage("b", ["a"])]
    with pytest.raises(ValueError, match="dependency cycle"):
        StandardPipeline._validate_stages(stages)


def test_downstream_stage_reloads_upstream_from_zarr(
    tmp_path: Path, client: Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A downstream stage must read its inputs from Zarr, not reuse the in-memory graph.

    A tiny two-stage pipeline is executed while the on-disk ``upstream`` output is
    corrupted immediately after it is written. If ``downstream`` reloaded the
    upstream result from Zarr it will observe the corrupted value; if it reused
    the in-memory Dask graph it would see the original values.
    """
    pipeline = StandardPipeline(_config(tmp_path))
    shape = (N_FRAMES, N_ROWS, N_REPS, N_COLS)

    upstream = PipelineStage(
        name="upstream",
        output_name="upstream",
        inputs=[],
        compute_fn=lambda _inputs, _ctx: da.from_array(np.ones(shape, dtype="float64"), chunks=shape),  # type: ignore[reportArgumentType]
        description="upstream",
    )
    downstream = PipelineStage(
        name="downstream",
        output_name="downstream",
        inputs=["upstream"],
        compute_fn=lambda inputs, _ctx: inputs["upstream"] * 2.0,
        description="downstream",
    )

    original_write = StandardPipeline._write_to_zarr

    def corrupting_write(self: StandardPipeline, arr: da.Array, path: Path, c: Client) -> None:
        original_write(self, arr, path, c)
        if path.name == "upstream":
            zarr.open_array(str(path), mode="r+")[:] = 3.0

    monkeypatch.setattr(StandardPipeline, "_write_to_zarr", corrupting_write)

    pipeline._execute_pipeline([upstream, downstream], _ctx(pipeline, client))

    result = np.asarray(da.from_zarr(pipeline.paths.temp_root / "downstream").compute())
    # 3.0 (corrupted upstream) * 2 == 6.0, not 1.0 * 2 == 2.0.
    np.testing.assert_array_equal(result, np.full(shape, 6.0))


def test_write_to_zarr_preserves_chunks(tmp_path: Path, client: Client) -> None:
    pipeline = StandardPipeline(_config(tmp_path))
    data = np.arange(N_FRAMES * N_ROWS * N_REPS * N_COLS, dtype="float64").reshape(N_FRAMES, N_ROWS, N_REPS, N_COLS)
    arr = da.from_array(data, chunks=(N_FRAMES, N_ROWS, N_REPS, N_COLS))  # type: ignore[reportArgumentType]

    target = tmp_path / "written.zarr"
    pipeline._write_to_zarr(arr, target, client)

    out = zarr.open_array(str(target), mode="r")
    assert out.shape == (N_FRAMES, N_ROWS, N_REPS, N_COLS)
    assert out.chunks == (N_FRAMES, N_ROWS, N_REPS, N_COLS)
    np.testing.assert_array_equal(np.asarray(out[:]), data)


def test_to_pipeline_registry(tmp_path: Path) -> None:
    pipeline = StandardPipeline(_config(tmp_path))
    stages = pipeline._declare_stages()

    # _to_pipeline_registry reads each stage from its on-disk zarr path.
    for stage in stages:
        zarr.open_array(
            str(pipeline.paths.temp_root / stage.output_name),
            mode="w",
            shape=(2, 2),
            chunks=(2, 2),
            dtype="float64",
            zarr_format=3,
        )

    registry = pipeline._to_pipeline_registry(stages, pipeline.config)

    assert {s.name for s in registry.archived()} == {
        "median",
        "slopes",
        "signals_slope_corr",
        "signals",
        "pixel_fit",
    }
    assert registry.stage("median").description == "Pixel-wise median across frames"
    # The fit stage carries its parameter labels through to the registry.
    assert registry.stage("pixel_fit").attrs["param_names"][0] == "w1"


def test_summary_lists_stages_inputs_and_archive(tmp_path: Path) -> None:
    text = StandardPipeline(_config(tmp_path)).summary()
    lines = text.splitlines()

    median_line = next(line for line in lines if "<-" in line and line.split("<-")[0].strip() == "median")
    assert "raw_pixelwise" in median_line
    assert "-> archive" in median_line

    raw_line = next(line for line in lines if "<-" in line and line.split("<")[0].strip() == "raw_framewise")
    assert "(source)" in raw_line
    assert "[no archive]" in raw_line


def test_pixel_fit_attrs_round_trip_to_archive(tmp_path: Path, client: Client, monkeypatch: pytest.MonkeyPatch) -> None:
    """A full pipeline run writes pixel_fit ParamSpec attrs to Zarr and the HDF5 archive."""
    # run() invokes the preflight validator, whose resource check reads the
    # machine's resources; pin them so the test is environment-independent.
    monkeypatch.setattr("apantias.runtime.resources.get_resources", lambda: (4, 32768))
    n_fit_frames = 50
    config = AppSettings(
        frame=FrameSettings(n_frames=n_fit_frames, n_rows=N_ROWS, n_reps=N_REPS, n_cols=N_COLS),
        analysis=AnalysisSettings(
            h5_file=tmp_path / "data.h5",
            zarr_temp=tmp_path / "temp.zarr",
            h5_archive=tmp_path / "archive.h5",
            keep_zarr_temp=True,
        ),
    )
    pipeline = StandardPipeline(config, client=client)

    # 3-Gaussian mixture raw data so the per-pixel fit can converge.
    rng = np.random.default_rng(42)
    components: npt.NDArray[np.int64] = rng.choice(3, size=(n_fit_frames, N_ROWS, N_REPS, N_COLS), p=[0.3, 0.3, 0.4])
    locs = np.array([-2.0, 0.0, 2.0])
    raw: npt.NDArray[np.float64] = rng.normal(locs[components], 0.5).astype(np.float64)
    with h5py.File(config.analysis.h5_file, "w") as f:
        f.create_dataset("data", data=raw)

    archived = pipeline.run()
    assert "pixel_fit" in archived

    # HDF5 archive carries the labels.
    with h5py.File(config.analysis.h5_archive, "r") as f:
        ds = f["pixel_fit"]
        assert [str(x) for x in ds.attrs["param_names"]] == [  # type: ignore[reportGeneralTypeIssues]
            "w1",
            "w2",
            "w3",
            "mu1",
            "mu2",
            "mu3",
            "sigma",
            "converged",
        ]
        assert "param_descriptions" in ds.attrs

    # Temp Zarr also carries the labels before cleanup.
    z = zarr.open_array(str(pipeline.paths.temp_root / "pixel_fit"), mode="r")
    assert list(z.attrs["param_names"]) == [  # type: ignore[reportArgumentType]
        "w1",
        "w2",
        "w3",
        "mu1",
        "mu2",
        "mu3",
        "sigma",
        "converged",
    ]


def test_pipeline_handles_nans_after_slope_masking(tmp_path: Path, client: Client) -> None:
    """NaNs introduced by slope outlier masking must propagate through signals and pixel_fit."""
    n_frames = 50
    config = AppSettings(
        frame=FrameSettings(n_frames=n_frames, n_rows=N_ROWS, n_reps=N_REPS, n_cols=N_COLS),
        analysis=AnalysisSettings(zarr_temp=tmp_path / "temp.zarr"),
    )
    pipeline = StandardPipeline(config)

    shape = (n_frames, N_ROWS, N_REPS, N_COLS)
    rng = np.random.default_rng(42)
    signals_corr_data: npt.NDArray[np.float64] = np.zeros(shape, dtype=np.float64)

    # Good pixels: 3-Gaussian mixture, identical across reps -> slope ~0.
    for row in range(N_ROWS):
        for col in range(N_COLS):
            if row == 0 and col == 0:
                continue
            pixel = _make_mixture_pixel(n_frames, rng)
            signals_corr_data[:, row, :, col] = pixel[:, None]

    # Outlier pixel (0, 0): huge slope between reps -> masked with NaN.
    signals_corr_data[:, 0, 0, 0] = _make_mixture_pixel(n_frames, rng)
    signals_corr_data[:, 0, 1, 0] = signals_corr_data[:, 0, 0, 0] + 100.0

    signals_corr = PipelineStage(
        name="signals_corr",
        output_name="signals_corr",
        inputs=[],
        compute_fn=lambda _inputs, _ctx: da.from_array(
            signals_corr_data,
            chunks=signals_corr_data.shape,  # type: ignore[reportArgumentType]
        ),
        description="signals_corr",
    )
    slopes_stage = PipelineStage(
        name="slopes",
        output_name="slopes",
        inputs=["signals_corr"],
        compute_fn=lambda inputs, _ctx: stats.compute_slopes(inputs["signals_corr"]),
        description="slopes",
    )
    signals_slope_corr = PipelineStage(
        name="signals_slope_corr",
        output_name="signals_slope_corr",
        inputs=["signals_corr", "slopes"],
        compute_fn=lambda inputs, _ctx: stats.mask_bad_slopes(
            inputs["slopes"],
            inputs["signals_corr"],
            slope_threshold=3.0,
        ),
        description="signals_slope_corr",
    )
    signals_stage = PipelineStage(
        name="signals",
        output_name="signals",
        inputs=["signals_slope_corr"],
        compute_fn=lambda inputs, _ctx: stats.compute_signals_mean(inputs["signals_slope_corr"]),
        description="signals",
    )
    pixel_fit_stage = PipelineStage(
        name="pixel_fit",
        output_name="pixel_fit",
        inputs=["signals"],
        compute_fn=lambda inputs, _ctx: apply_pixelwise(
            inputs["signals"],
            fit_to_pixel_params,
            n_params=GMM_PARAM_SPEC.n_params,
            n_tiles=1,
        ),
        description="pixel_fit",
    )

    pipeline._execute_pipeline(
        [signals_corr, slopes_stage, signals_slope_corr, signals_stage, pixel_fit_stage],
        _ctx(pipeline, client),
    )

    signals_result = np.asarray(da.from_zarr(pipeline.paths.temp_root / "signals").compute())
    assert np.all(np.isnan(signals_result[:, 0, 0]))

    pixel_fit_result = np.asarray(da.from_zarr(pipeline.paths.temp_root / "pixel_fit").compute())
    assert pixel_fit_result[0, 0, -1] == 0.0
    assert np.all(np.isnan(pixel_fit_result[0, 0, :-1]))
