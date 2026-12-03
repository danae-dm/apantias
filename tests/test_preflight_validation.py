"""Tests for the non-offset preflight validation checks."""

# h5py ships incomplete stubs; relax the strict unknown-type checks here.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from pathlib import Path

import h5py  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
import pytest

from apantias.preflight import PreflightError, PreflightValidator
from apantias.settings import AnalysisSettings, AppSettings, RangeSpec

# Asymmetric layout (n_frames, n_rows, n_reps, n_cols).
RAW_SHAPE = (4, 3, 6, 5)


@pytest.fixture(autouse=True)
def _mock_resources(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("apantias.runtime.resources.get_resources", lambda: (4, 32768))


def _write_raw(tmp_path: Path) -> Path:
    raw = tmp_path / "raw.h5"
    with h5py.File(raw, "w") as f:
        f.create_dataset("raw", data=np.zeros(RAW_SHAPE, dtype="uint16"))
    return raw


def _settings(h5_file: Path, **analysis_kwargs: object) -> AppSettings:
    return AppSettings(analysis=AnalysisSettings(h5_file=h5_file, **analysis_kwargs))  # type: ignore[arg-type]


def test_missing_h5_file(tmp_path: Path) -> None:
    with pytest.raises(PreflightError, match="not found"):
        PreflightValidator(_settings(tmp_path / "nope.h5")).validate(quiet=True)


def test_no_datasets(tmp_path: Path) -> None:
    empty = tmp_path / "empty.h5"
    with h5py.File(empty, "w") as f:
        f.create_group("only_a_group")
    with pytest.raises(PreflightError, match="contains no datasets"):
        PreflightValidator(_settings(empty)).validate(quiet=True)


def test_multiple_datasets(tmp_path: Path) -> None:
    multi = tmp_path / "multi.h5"
    with h5py.File(multi, "w") as f:
        f.create_dataset("a", data=np.zeros(RAW_SHAPE, dtype="uint16"))
        f.create_dataset("b", data=np.zeros((2, 2)))
    with pytest.raises(PreflightError, match="exactly 1 dataset"):
        PreflightValidator(_settings(multi)).validate(quiet=True)


def test_non_4d_dataset(tmp_path: Path) -> None:
    flat = tmp_path / "3d.h5"
    with h5py.File(flat, "w") as f:
        f.create_dataset("d", data=np.zeros((2, 3, 4), dtype="uint16"))
    with pytest.raises(PreflightError, match="4-dimensional"):
        PreflightValidator(_settings(flat)).validate(quiet=True)


def test_frames_range_start_out_of_bounds(tmp_path: Path) -> None:
    cfg = _settings(_write_raw(tmp_path), frames_range=RangeSpec(start=99, stop=-1, step=1))
    with pytest.raises(PreflightError, match="frames_range.start"):
        PreflightValidator(cfg).validate(quiet=True)


def test_frames_range_stop_exceeds_dataset(tmp_path: Path) -> None:
    cfg = _settings(_write_raw(tmp_path), frames_range=RangeSpec(start=0, stop=99, step=1))
    with pytest.raises(PreflightError, match="exceeds total frames"):
        PreflightValidator(cfg).validate(quiet=True)


def test_frames_range_selects_zero(tmp_path: Path) -> None:
    cfg = _settings(_write_raw(tmp_path), frames_range=RangeSpec(start=3, stop=3, step=1))
    with pytest.raises(PreflightError, match="selects 0 frames"):
        PreflightValidator(cfg).validate(quiet=True)


def test_nreps_range_start_out_of_bounds(tmp_path: Path) -> None:
    cfg = _settings(_write_raw(tmp_path), nreps_range=RangeSpec(start=99, stop=-1, step=1))
    with pytest.raises(PreflightError, match="nreps_range.start"):
        PreflightValidator(cfg).validate(quiet=True)


def test_nreps_range_stop_below_minus_one(tmp_path: Path) -> None:
    cfg = _settings(_write_raw(tmp_path), nreps_range=RangeSpec(start=0, stop=-2, step=1))
    with pytest.raises(PreflightError, match="must be >= -1"):
        PreflightValidator(cfg).validate(quiet=True)


def test_populate_frame_settings(tmp_path: Path) -> None:
    """validate() returns a copy with dimensions inferred and stop=-1 resolved."""
    cfg = _settings(_write_raw(tmp_path))
    enriched = PreflightValidator(cfg).validate(quiet=True)

    assert enriched.frame.n_frames == RAW_SHAPE[0]
    assert enriched.frame.n_rows == RAW_SHAPE[1]
    assert enriched.frame.n_reps == RAW_SHAPE[2]
    assert enriched.frame.n_cols == RAW_SHAPE[3]
    # stop=-1 is resolved to the concrete dataset size.
    assert enriched.analysis.frames_range.stop == RAW_SHAPE[0]
    assert enriched.analysis.nreps_range.stop == RAW_SHAPE[2]


def test_ext_offset_h5_multiple_datasets(tmp_path: Path) -> None:
    """An HDF5 offset reference without a dataset path must hold exactly one dataset."""
    ext = tmp_path / "ext_offset.h5"
    with h5py.File(ext, "w") as f:
        f.create_dataset("a", data=np.zeros((RAW_SHAPE[1], RAW_SHAPE[3])))
        f.create_dataset("b", data=np.zeros((2, 2)))
    cfg = _settings(_write_raw(tmp_path), ext_offset=ext)
    with pytest.raises(PreflightError, match="exactly 1 dataset"):
        PreflightValidator(cfg).validate(quiet=True)
