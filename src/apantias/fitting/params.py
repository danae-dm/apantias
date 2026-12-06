"""Descriptions of the scalar parameters produced by fitting routines.

A fit emits one scalar per *parameter index*, stacked along a trailing array
axis (e.g. ``(n_rows, n_cols, n_params)``). ``ParamSpec`` is the single source of
truth that maps that index to a human-readable label, so the on-disk array
(Zarr/HDF5) documents itself and downstream code never has to guess the ordering.

The spec is intentionally colocated with the fit function that produces the
ordering: the function and the spec must be changed together.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["ParamSpec"]


@dataclass(frozen=True)
class ParamSpec:
    """Ordered, labelled description of a fit's scalar parameters.

    Parameters
    ----------
    names:
        One label per parameter, in the same order as the trailing axis of the
        fitted array. Must be non-empty and unique.
    units:
        Optional unit string per parameter. If given, must match ``names`` in
        length (use ``""`` for dimensionless parameters).
    descriptions:
        Optional longer description per parameter. If given, must match
        ``names`` in length.
    """

    names: tuple[str, ...]
    units: tuple[str, ...] = ()
    descriptions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        n = len(self.names)
        if n == 0:
            raise ValueError("ParamSpec.names must contain at least one parameter")
        if len(set(self.names)) != n:
            raise ValueError(f"ParamSpec.names must be unique, got {self.names}")
        for label, seq in (("units", self.units), ("descriptions", self.descriptions)):
            if seq and len(seq) != n:
                raise ValueError(f"ParamSpec.{label} has {len(seq)} entries, expected {n}")

    @property
    def n_params(self) -> int:
        """Number of scalar parameters (the length of the trailing axis)."""
        return len(self.names)

    def to_attrs(self) -> dict[str, Any]:
        """Return the labels as JSON/HDF5-serialisable dataset attributes.

        The returned mapping is written verbatim to the Zarr array attributes and
        copied onto the HDF5 dataset attributes so the archive is self-describing.
        """
        attrs: dict[str, Any] = {"param_names": list(self.names)}
        if self.units:
            attrs["param_units"] = list(self.units)
        if self.descriptions:
            attrs["param_descriptions"] = list(self.descriptions)
        return attrs
