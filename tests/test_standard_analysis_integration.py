"""End-to-end integration test for StandardPipeline on tiny synthetic data."""

# Spawning a real Dask cluster and Zarr stores is integration territory; the
# library objects involved are only partially typed, so relax strict checks here.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from pathlib import Path

import h5py  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
import pytest

from apantias.pipelines import StandardPipeline
from apantias.settings import AnalysisSettings, AppSettings, FrameSettings, RuntimeSettings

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
