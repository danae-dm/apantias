"""Tests for apantias.settings."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from pytest import MonkeyPatch

from apantias.settings import AppSettings, RangeSpec, load_config, resolve_config


def test_rangespec_length() -> None:
    assert len(RangeSpec(start=0, stop=10, step=1)) == 10
    assert len(RangeSpec(start=0, stop=10, step=2)) == 5
    assert len(RangeSpec(start=5, stop=5, step=1)) == 0


def test_rangespec_iteration() -> None:
    spec = RangeSpec(start=0, stop=5, step=2)
    assert list(spec) == [0, 2, 4]


def test_rangespec_resolve_stop() -> None:
    # -1 means "up to the dataset size"; any other stop is used verbatim.
    assert RangeSpec(start=0, stop=-1, step=1).resolve_stop(10) == 10
    assert RangeSpec(start=0, stop=5, step=1).resolve_stop(10) == 5


def test_rangespec_indices_and_count() -> None:
    spec = RangeSpec(start=1, stop=7, step=2)
    assert spec.indices(100) == [1, 3, 5]
    assert spec.count(100) == 3
    # stop=-1 resolves against the provided size.
    assert RangeSpec(start=0, stop=-1, step=1).count(4) == 4


def test_rangespec_len_requires_size() -> None:
    with pytest.raises(ValueError, match="dataset size"):
        len(RangeSpec(start=0, stop=-1, step=1))


def test_rangespec_rejects_zero_step() -> None:
    with pytest.raises(ValidationError):
        RangeSpec(start=0, stop=5, step=0)


def test_load_config_creates_default(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    # Avoid hanging on resource auto-detection in restricted environments.
    monkeypatch.setattr("apantias.runtime.resources.get_resources", lambda: (4, 8192))
    config_path = tmp_path / "default.yaml"
    assert not config_path.exists()
    cfg = load_config(config_path, quiet=True)
    assert config_path.exists()
    data = yaml.safe_load(config_path.read_text())
    assert "runtime" in data
    assert "frame" in data
    assert "analysis" in data
    assert cfg.runtime.min_worker_memory_mb == 4096


def test_load_config_round_trip(tmp_path: Path) -> None:
    """A generated default.yaml must validate against the same strict loader."""
    config_path = tmp_path / "default.yaml"
    first = load_config(config_path, quiet=True)
    # Reading the file back must succeed and preserve the concrete values,
    # i.e. the writer emits every non-excluded field the validator demands.
    second = load_config(config_path, quiet=True)
    assert second.frame.n_rows == first.frame.n_rows == 64
    assert second.frame.n_cols == first.frame.n_cols == 64
    assert second.runtime.min_worker_memory_mb == first.runtime.min_worker_memory_mb
    assert second.analysis.raw_sign_flip == first.analysis.raw_sign_flip


def test_load_config_missing_field_raises(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Loading a YAML with missing fields must raise ValueError (not silently default)."""
    monkeypatch.setattr("apantias.runtime.resources.get_resources", lambda: (4, 8192))

    yaml_content = """
runtime:
  dask_temp: /tmp/dask
  dask_dashboard: false
  dask_nanny: false
  min_worker_memory_mb: 2048
frame:
  target_chunk_mb: 150
analysis:
  h5_file: /tmp/data.h5
  zarr_temp: /tmp/temp.zarr
  keep_zarr_temp: false
  h5_archive: /tmp/archive.h5
  ext_offset: null
  nreps_range:
    start: 0
    stop: -1
    step: 1
  frames_range:
    start: 0
    stop: -1
    step: 1
  slope_threshold: 3
  second_offset: true
  # raw_sign_flip intentionally omitted
"""
    config_path = tmp_path / "incomplete.yaml"
    config_path.write_text(yaml_content)

    with pytest.raises(ValueError) as exc_info:
        load_config(config_path, quiet=True)

    assert "raw_sign_flip" in str(exc_info.value)


def test_load_config_rejects_unknown_field(tmp_path: Path) -> None:
    """extra="forbid" must reject unknown keys instead of silently ignoring them."""
    config_path = tmp_path / "default.yaml"
    load_config(config_path, quiet=True)  # write a complete config first
    config_path.write_text(config_path.read_text() + "bogus_key: 1\n")

    with pytest.raises(ValidationError):
        load_config(config_path, quiet=True)


def test_appsettings_rejects_unknown_field() -> None:
    with pytest.raises(ValidationError):
        AppSettings.model_validate({"bogus_key": 1})


def test_resolve_config_passthrough() -> None:
    cfg = AppSettings()
    assert resolve_config(cfg) is cfg


def test_resolve_config_from_path(tmp_path: Path) -> None:
    config_path = tmp_path / "default.yaml"
    created = load_config(config_path, quiet=True)
    loaded = resolve_config(config_path)
    assert loaded.frame.n_rows == created.frame.n_rows
    assert loaded.analysis.h5_file == created.analysis.h5_file
