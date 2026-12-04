"""On-disk layout of the temporary Zarr store used by the standard analysis."""

from dataclasses import dataclass
from pathlib import Path

from apantias.settings import AnalysisSettings


@dataclass(frozen=True)
class AnalysisPaths:
    """Location of the single temporary Zarr root used by the analysis.

    Every store the pipeline touches - the raw HDF5 conversion (``raw_framewise``,
    ``raw_pixelwise``) and each analysis product (``median``, ``signals``, ...) -
    lives directly under ``temp_root``. The layout is owned by the pipeline, whose
    stages resolve to ``<temp_root>/<output_name>``, so this class deliberately
    lists no individual arrays to avoid a second, drifting definition of the same
    layout.
    """

    temp_root: Path

    @classmethod
    def from_settings(cls, analysis: AnalysisSettings) -> "AnalysisPaths":
        return cls(temp_root=Path(analysis.zarr_temp))
