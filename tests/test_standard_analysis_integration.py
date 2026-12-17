"""End-to-end integration test for StandardPipeline on tiny synthetic data."""

# Spawning a real Dask cluster and Zarr stores is integration territory; the
# library objects involved are only partially typed, so relax strict checks here.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from pathlib import Path
from typing import Any

import h5py  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
import pytest

from apantias.pipelines import StandardPipeline
from apantias.settings import AnalysisSettings, AppSettings, FrameSettings, RangeSpec, RuntimeSettings

# Asymmetric detector geometry (all dimensions distinct): a bug that swapped the
# two spatial axes (rows <-> cols) would change the shapes/values of every output
# and be visible here.
N_FRAMES, N_ROWS, N_REPS, N_COLS = 12, 3, 6, 5


@pytest.fixture(autouse=True)
def _mock_resources(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make integration tests deterministic and independent of the host machine."""
    monkeypatch.setattr("apantias.runtime.resources.get_resources", lambda: (4, 32768))


@pytest.fixture
def sample_h5_file(tmp_path: Path) -> Path:
    """Create a tiny synthetic HDF5 input file.

    Layout follows the pipeline convention (n_frames, n_rows, n_reps, n_cols).
    """
    h5_path = tmp_path / "input.h5"
    rng = np.random.default_rng(42)
    data = rng.integers(0, 1000, size=(N_FRAMES, N_ROWS, N_REPS, N_COLS), dtype=np.uint16)
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("data", data=data)
    return h5_path


@pytest.fixture
def config(tmp_path: Path, sample_h5_file: Path) -> AppSettings:
    """Build a fully tmp_path-scoped configuration.

    AppSettings is a frozen Pydantic model, so paths are provided at
    construction time rather than assigned afterwards.
    """
    return AppSettings(
        runtime=RuntimeSettings(dask_temp=tmp_path / "dask_temp"),
        frame=FrameSettings(
            n_frames=N_FRAMES,
            n_rows=N_ROWS,
            n_reps=N_REPS,
            n_cols=N_COLS,
        ),
        analysis=AnalysisSettings(
            h5_file=sample_h5_file,
            zarr_temp=tmp_path / "temp.zarr",
            h5_archive=tmp_path / "archive.h5",
            slope_threshold=0.0,
        ),
    )


def _with_keep_zarr_temp(config: AppSettings, keep: bool) -> AppSettings:
    """Return a copy of *config* with ``analysis.keep_zarr_temp`` set to *keep*."""
    return config.model_copy(update={"analysis": config.analysis.model_copy(update={"keep_zarr_temp": keep})})


def test_keep_zarr_temp_preserves_store(config: AppSettings) -> None:
    """When keep_zarr_temp is True, the temporary Zarr store survives cleanup."""
    config = _with_keep_zarr_temp(config, True)
    StandardPipeline(config).run()

    temp_root = Path(config.analysis.zarr_temp)
    assert temp_root.is_dir(), "Temporary Zarr store was removed despite keep_zarr_temp=True"
    assert (temp_root / "median").exists(), "Expected Zarr output missing from preserved store"


def test_default_cleanup_removes_store(config: AppSettings) -> None:
    """By default the temporary Zarr store is removed after archiving."""
    StandardPipeline(config).run()
    assert not Path(config.analysis.zarr_temp).is_dir(), "Temporary Zarr store was not cleaned up"


def test_pipeline_golden_values_with_step_ranges(tmp_path: Path) -> None:
    """End-to-end numerical correctness with frames_range/nreps_range step != 1.

    Every archived statistic is compared against the same reduction computed
    directly with NumPy from the raw input, using the actual frame and
    repetition indices selected by the ranges (slope fitting included). This
    is the golden-value test for the whole analysis chain.
    """
    n_frames, n_rows, n_reps, n_cols = 12, 3, 6, 5
    rng = np.random.default_rng(7)
    base = rng.integers(100, 900, size=(n_rows, n_reps, n_cols)).astype(np.int64)
    data = np.empty((n_frames, n_rows, n_reps, n_cols), dtype=np.uint16)
    for frame in range(n_frames):
        data[frame] = (base + frame).astype(np.uint16)

    h5_path = tmp_path / "input.h5"
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("data", data=data)

    frames_range = RangeSpec(start=1, stop=-1, step=2)  # frames 1, 3, 5, 7, 9, 11
    nreps_range = RangeSpec(start=1, stop=5, step=2)  # reps 1, 3
    config = AppSettings(
        runtime=RuntimeSettings(dask_temp=tmp_path / "dask_temp"),
        frame=FrameSettings(n_frames=n_frames, n_rows=n_rows, n_reps=n_reps, n_cols=n_cols),
        analysis=AnalysisSettings(
            h5_file=h5_path,
            zarr_temp=tmp_path / "temp.zarr",
            h5_archive=tmp_path / "archive.h5",
            frames_range=frames_range,
            nreps_range=nreps_range,
            slope_threshold=3.0,
            raw_sign_flip=False,
        ),
    )

    archived = StandardPipeline(config).run()
    assert set(archived) == {"median", "slopes", "signals_slope_corr", "signals", "pixel_fit"}

    # --- Independent NumPy reference over the exact selected indices ---
    frame_indices = frames_range.indices(n_frames)
    rep_indices = nreps_range.indices(n_reps)

    raw = data[frame_indices][:, :, rep_indices, :].astype(np.float64)
    median = np.median(raw, axis=0)  # (rows, reps_sel, cols)
    offset_corr = raw - median[None]
    common_modes = np.median(offset_corr, axis=3)  # (frames, rows, reps_sel)
    signals_corr = offset_corr - common_modes[:, :, :, None]

    # Slope versus the *actual* repetition indices [1, 3].
    x = np.asarray(rep_indices, dtype=np.float64)
    x_dev = x - x.mean()
    slopes = (signals_corr * x_dev[None, None, :, None]).sum(axis=2) / float((x_dev**2).sum())

    # Scaled-MAD outlier masking with the same semantics as mask_bad_slopes.
    center = np.median(slopes)
    scaled_mad = np.median(np.abs(slopes - center)) * 1.4826
    outliers = np.abs(slopes - center) > 3.0 * scaled_mad
    signals_slope_corr = np.where(outliers[:, :, None, :], np.nan, signals_corr)
    signals = signals_slope_corr.mean(axis=2)  # NaNs propagate, like da.mean

    with h5py.File(config.analysis.h5_archive, "r") as f:
        median_ds: Any = f["median"]
        slopes_ds: Any = f["slopes"]
        signals_slope_ds: Any = f["signals_slope_corr"]
        signals_ds: Any = f["signals"]
        pixel_fit_ds: Any = f["pixel_fit"]
        np.testing.assert_allclose(np.asarray(median_ds[...]), median, rtol=1e-10)
        np.testing.assert_allclose(np.asarray(slopes_ds[...]), slopes, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(np.asarray(signals_slope_ds[...]), signals_slope_corr, rtol=1e-10)
        np.testing.assert_allclose(np.asarray(signals_ds[...]), signals, rtol=1e-10)

        pixel_fit = np.asarray(pixel_fit_ds[...])
        # Only 6 selected frames per pixel: the fit requires >= 10 points, so
        # every pixel must report a failed fit (converged=0) rather than raise.
        assert np.all(pixel_fit[..., -1] == 0.0)
        assert np.all(np.isnan(pixel_fit[..., :-1]))
