"""
All settings for apantias. A run is characterised by its settings file.

Settings are loaded from a single YAML file with :func:`load_config`. If no
path is given and no ``default.yaml`` exists, a complete default config is
written to the current directory and returned.

Settings are grouped into sections, one nested model per group:

    - ``runtime``: Dask cluster handling and resource limits,
    - ``frame``: detector layout (inferred dimensions + chunking target),
    - ``analysis``: input/output paths, ranges and analysis parameters.

Rules of the settings system:

    - Every non-excluded field — top-level and nested alike — MUST be present
      in the YAML file, even when the model has a default. An incomplete or
      stale config fails loudly with the missing field names instead of
      silently falling back to internal defaults.
    - ``schema_version`` records the YAML layout version. Bump it when the
      layout changes so stale configs are detected explicitly.
    - ``None`` is serialised as YAML ``null``; a bare ``None`` would load back
      as the string "None".
    - Fields with ``exclude=True`` (e.g. the inferred frame dimensions) are
      runtime-only and populated by the preflight validator, not by YAML.

How to add a new settings class:
    - Define the class (e.g. ``LoggingSettings``)
    - Add it to the ``AppSettings`` class

How to add a new parameter to an existing class:
    - just add it to the class
    - don't forget a default and a description
    - the generated ``default.yaml`` then includes it; users regenerate their
      config rather than editing it (schema backward compatibility is not
      guaranteed)
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar, cast, get_origin

import yaml
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_CONFIG_FILE = Path("default.yaml")
# Teach pyYAML how to dump Path objects.  add_representer matches *exact*
# types only, and on Linux paths are PosixPath (a Path subclass), so a
# multi-representer is required — otherwise paths are serialised with a
# python-specific tag that yaml.safe_load refuses to read back.
yaml.add_multi_representer(Path, lambda dumper, data: dumper.represent_str(str(data)))


class RangeSpec(BaseModel):
    model_config = ConfigDict(frozen=True)
    # start is inclusive
    start: int
    # stop is exclusive! -1 means up to the end of the dataset dimension
    stop: int
    step: int = Field(default=1, ge=1)

    def resolve_stop(self, size: int) -> int:
        """Resolve stop: -1 becomes dataset size."""
        return size if self.stop == -1 else self.stop

    def indices(self, size: int) -> list[int]:
        """Generate concrete indices resolved against dataset dimension size."""
        return list(range(self.start, self.resolve_stop(size), self.step))

    def count(self, size: int) -> int:
        """Return the number of elements selected when resolved against size."""
        return len(self.indices(size))

    def __len__(self) -> int:
        """Number of selected indices; requires a concrete ``stop``.

        Ceiling division (``(stop - start + step - 1) // step``), clamped at 0
        for empty (``start >= stop``) ranges.
        """
        if self.stop == -1:
            raise ValueError(
                "Cannot compute len() of RangeSpec with stop=-1 without dataset size. "
                "Use .count(size) or .indices(size)."
            )
        return max(0, (self.stop - self.start + self.step - 1) // self.step)

    def __iter__(self) -> Iterator[int]:  # type: ignore[reportIncompatibleMethodOverride]
        """Yield the concrete indices, consistent with ``__len__``.

        Raises ValueError for ``stop=-1`` exactly like ``__len__`` (the count is
        unknown without a dataset size), so ``len(spec) == len(list(spec))``
        always holds. Implemented as a generator so the (frozen) model stays
        stateless and iterations are independent and re-entrant.
        """
        if self.stop == -1:
            raise ValueError(
                "Cannot iterate a RangeSpec with stop=-1 without dataset size. Use .indices(size) or .count(size)."
            )
        yield from range(self.start, self.stop, self.step)


class RuntimeSettings(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")
    dask_temp: Path = Field(
        default=Path("/tmp/dask_temp"),
        description="Path to dasks temp storage, use fast storage options here",
    )
    dask_dashboard: bool = Field(
        default=False,
        description="If True, start the Dask dashboard and print an SSH tunnel command. Adds startup overhead.",
    )
    dask_nanny: bool = Field(
        default=True,
        description=(
            "If True, use a Dask Nanny process per worker, which can restart failed workers. "
            "If False, start workers directly; faster startup but no automatic worker restart."
        ),
    )
    min_worker_memory_mb: int = Field(
        default=4096,
        ge=256,
        description=(
            "Minimum RAM in MB per Dask worker. All available cores are used by default; "
            "the worker count is only reduced when total RAM is too small to guarantee "
            "this amount for every worker."
        ),
    )


class FrameSettings(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    # Inferred from HDF5 at runtime (hidden from YAML)
    # Array layout (see README): (n_frames, n_rows, n_reps, n_cols) — n_rows is
    # the number of readout lines per frame (axis 1), n_cols the pixels per
    # readout line (axis 3).
    n_frames: int = Field(default=0, exclude=True, description="Total number of frames (inferred from HDF5)")
    n_rows: int = Field(
        default=64, exclude=True, description="Readout lines per frame, array axis 1 (inferred from HDF5)"
    )
    n_cols: int = Field(
        default=64, exclude=True, description="Pixels per readout line, array axis 3 (inferred from HDF5)"
    )
    n_reps: int = Field(default=200, exclude=True, description="Number of repetitions (inferred from HDF5)")

    # User-visible configuration (kept in YAML)
    target_chunk_mb: int = Field(
        default=100,
        ge=1,
        description="Target chunk size in MB for frame writes.",
    )

    # Backwards-compatible aliases used by the binary/Zarr I/O pipeline.
    # These are simple property aliases so the public API can use the shorter
    # names (rows/cols/nreps) while the YAML/serialised model keeps the more
    # explicit n_* names.
    @property
    def rows(self) -> int:
        return self.n_rows

    @property
    def cols(self) -> int:
        return self.n_cols

    @property
    def nreps(self) -> int:
        return self.n_reps

    @property
    def target_chunk_bytes(self) -> int:
        return self.target_chunk_mb * 1024 * 1024


class AnalysisSettings(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")
    h5_file: Path = Field(default=Path("data.h5"), description="Path to h5 file with raw data")
    zarr_temp: Path = Field(
        default=Path("temp.zarr"),
        description="Path to the single temporary Zarr store used for raw data and all analysis products.",
    )
    keep_zarr_temp: bool = Field(
        default=False,
        description=(
            "If True, do not delete the temporary Zarr store after archiving. "
            "Useful for debugging. The store will be overwritten if the analysis is run multiple times."
        ),
    )
    h5_archive: Path = Field(default=Path("archive.h5"), description="Path to h5 archive")
    ext_offset: Path | None = Field(
        default=None,
        description="Path to ext offset: a zarr store, or an HDF5 dataset ('offsets.h5/internal/dataset/path')",
    )
    nreps_range: RangeSpec = Field(
        default=RangeSpec(start=0, stop=-1, step=1), description="Nreps range [start, stop, step] default stop=-1"
    )
    frames_range: RangeSpec = Field(
        default=RangeSpec(start=0, stop=-1, step=1), description="Frames range [start, stop, step] default stop=-1"
    )
    slope_threshold: float = Field(
        default=3.0,
        description=(
            "Multiplier for the slope outlier filter. "
            "Pixels whose slope deviates more than slope_threshold times the "
            "scaled median absolute deviation (MAD * 1.4826) from the median "
            "slope are masked with NaN in all repetitions before computing the "
            "mean signal. Set to 0.0 to disable the filter."
        ),
    )
    raw_sign_flip: bool = Field(
        default=True,
        description=(
            "If True, negate the raw detector data during HDF5→Zarr conversion. "
            "Note: this only guarantees consistency for internally computed offsets; "
            "external offsets must already match the chosen sign convention."
        ),
    )


class AppSettings(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")
    schema_version: int = Field(
        default=1,
        description=(
            "Version of the settings schema. Bumped when the YAML layout changes; "
            "stale configs are then rejected with a clear error instead of silently using defaults."
        ),
    )
    runtime: RuntimeSettings = Field(default_factory=RuntimeSettings)
    frame: FrameSettings = Field(default_factory=FrameSettings)
    analysis: AnalysisSettings = Field(default_factory=AnalysisSettings)


def _get_field_descriptions(model: type[BaseModel]) -> dict[str, str]:
    """Extract field descriptions from a Pydantic model."""
    descriptions: dict[str, str] = {}
    for field_name, field_info in model.model_fields.items():
        if field_info.description:
            descriptions[field_name] = field_info.description
    return descriptions


def _format_yaml_scalar(value: Any) -> str:
    """Format a scalar for the hand-written YAML config dump.

    ``None`` must be emitted as ``null``: a bare ``None`` is parsed by
    ``yaml.safe_load`` as the *string* ``"None"``, which would break the
    generated-config round trip (``load_config`` twice must yield the same
    settings).
    """
    if value is None:
        return "null"
    return str(value)


def _dump_config(cfg: AppSettings, path: Path) -> None:
    """Write default config to YAML with comments from field descriptions."""
    lines: list[str] = []

    dumped: dict[str, Any] = cfg.model_dump()
    for section_name, section_data in dumped.items():
        if not isinstance(section_data, dict):
            # Plain top-level scalar fields (e.g. schema_version).
            field_info = AppSettings.model_fields.get(section_name)
            if field_info is not None and field_info.description:
                lines.append(f"# {field_info.description}")
            lines.append(f"{section_name}: {_format_yaml_scalar(section_data)}")
            continue

        section_value = getattr(cfg, section_name)
        model = cast(type[BaseModel], type(section_value))
        descriptions = _get_field_descriptions(model)

        lines.append(f"{section_name}:")
        section_dict = cast(dict[str, Any], section_data)
        for key, value in section_dict.items():
            if key in descriptions:
                lines.append(f"  # {descriptions[key]}")
            if isinstance(value, dict):
                # Emit nested dicts as proper YAML blocks
                lines.append(f"  {key}:")
                nested = cast(dict[str, Any], value)
                for sub_key, sub_value in nested.items():
                    lines.append(f"    {sub_key}: {_format_yaml_scalar(sub_value)}")
            else:
                lines.append(f"  {key}: {_format_yaml_scalar(value)}")

    path.write_text("\n".join(lines) + "\n")


def _validate_complete(data: dict[str, Any], path: Path) -> list[str]:
    """Check that the loaded config has all required fields.

    Fields marked with `exclude=True` in their Pydantic definition are internal
    runtime parameters (e.g. inferred from HDF5) and are not expected in YAML.
    Every other field — top-level fields and nested sub-fields alike — MUST be
    explicitly present in the YAML file, regardless of whether it has a default
    value.  This prevents silent fallbacks to internal defaults when a config
    is edited or outdated (e.g. an entirely missing ``runtime:`` section).

    Returns a list of dotted field paths that are missing.  Empty list means
    the config is complete.  Malformed sections (a scalar where a mapping is
    expected) raise ``ValueError`` immediately with a clear message.
    """
    missing: list[str] = []

    for field_name, field_info in AppSettings.model_fields.items():
        if field_info.exclude:
            continue

        if field_name not in data:
            missing.append(field_name)
            continue

        section_data = data[field_name]
        # For Pydantic model fields (e.g. RuntimeSettings, AnalysisSettings),
        # check that every non-excluded sub-field is present in the YAML.
        # We check both the origin (for generic types like list[MyModel]) and
        # the annotation itself (for concrete classes where get_origin returns None).
        origin = get_origin(field_info.annotation)
        model_cls = origin if isinstance(origin, type) else None
        if model_cls is None and isinstance(field_info.annotation, type):
            model_cls = field_info.annotation
        if model_cls is not None and issubclass(model_cls, BaseModel):
            if not isinstance(section_data, dict):
                raise ValueError(
                    f"Config file {path}: section '{field_name}' must be a mapping, got {type(section_data).__name__}"
                )
            for sub_name, sub_info in model_cls.model_fields.items():
                # Skip internal fields marked with exclude=True
                if sub_info.exclude:
                    continue
                # All non-excluded fields must be present in the YAML,
                # even if they have a Pydantic default.
                if sub_name not in section_data:
                    missing.append(f"{field_name}.{sub_name}")

    return missing


def load_config(path: Path | None = None, *, quiet: bool = False) -> AppSettings:
    """
    Load configuration from a YAML file.

    - If *path* is ``None`` or the file does not exist: writes a complete
      ``default.yaml`` with sensible defaults to the current directory and
      returns it.
    - If *path* points to an existing file: reads, validates, and returns it.
      Raises ``ValueError`` with a detailed list of missing fields if the
      config is incomplete.

    Parameters
    ----------
    path :
        Path to a YAML config file.  Pass ``None`` (the default) to auto-
        generate a ``default.yaml`` in the current directory.
    quiet :
        If ``True``, suppress the config summary printed to stdout.
    """
    path = Path(path) if path else DEFAULT_CONFIG_FILE
    if not path.exists():
        print(f"No file {path} found.\nA file with defaults will be created at that location.")
        path.parent.mkdir(parents=True, exist_ok=True)
        cfg = AppSettings()
        _dump_config(cfg, path)
        if not quiet:
            print_config(cfg)
        return cfg

    data: Any = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} is empty or not a mapping")

    missing = _validate_complete(cast(dict[str, Any], data), path)
    if missing:
        hint = (
            f"\n  To generate a complete config, run:\n"
            f"    from apantias import settings\n"
            f"    settings.load_config(None)  # creates '{DEFAULT_CONFIG_FILE}'\n"
            f"  Then copy the generated file to '{path}' and adjust as needed."
        )
        raise ValueError(
            f"Config file '{path}' is missing the following required field(s):\n"
            + "\n".join(f"    - {f}" for f in missing)
            + hint
        )

    cfg = AppSettings.model_validate(data)
    if not quiet:
        print_config(cfg)
    return cfg


def resolve_config(source: Path | str | AppSettings | None = None) -> AppSettings:
    """Load settings from a YAML path, or return an existing AppSettings unchanged."""
    if isinstance(source, AppSettings):
        return source
    return load_config(None if source is None else Path(source))


def print_config(config: AppSettings) -> None:
    """Pretty print configuration values with their descriptions."""
    print("\n" + "=" * 50)
    print("Configuration Loaded:")
    print("=" * 50)

    dumped: dict[str, Any] = config.model_dump()
    for section_name, section in dumped.items():
        if not isinstance(section, dict):
            # Plain top-level scalar fields (e.g. schema_version).
            print(f"\n{section_name.upper()}: {section}")
            continue

        print(f"\n{section_name.upper()}:")
        section_value = getattr(config, section_name)
        descriptions = _get_field_descriptions(cast(type[BaseModel], type(section_value)))
        section_dict = cast(dict[str, Any], section)
        for field_name, value in section_dict.items():
            if field_name in descriptions:
                print(f"  # {descriptions[field_name]}")
            print(f"  {field_name}: {value}")

    print("\n" + "=" * 50 + "\n")
