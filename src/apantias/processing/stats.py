# dask.array statistical methods are not fully typed by its stubs; the runtime
# contract is a dask Array, so strict unknown-type checks are relaxed here.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Statistical reductions used by the standard analysis."""

import logging

import dask.array as da
import numpy as np

from .axis import COL, FRAME, REP

_MAD_SCALE = 1.4826  # scales MAD to approximate std for normal data

_logger = logging.getLogger(__name__)


def compute_median(data_p: da.Array) -> da.Array:
    """Compute pixel-wise median across frames.

    Args:
        data_p: Pixel-chunked data with shape (n_frames, n_rows, n_reps, n_cols).

    Returns:
        Median per pixel and repetition with shape (n_rows, n_reps, n_cols).
    """
    median_array: da.Array = da.median(data_p, axis=(FRAME))  # type: ignore[reportUnknownMemberType]
    # The result is tiny ((n_rows, n_reps, n_cols)); a single chunk keeps it
    # whole for the offset-correction stage's broadcast and the archive.
    return median_array.rechunk(-1)  # type: ignore[reportUnknownMemberType]


def compute_offset_corr(data_f: da.Array, offset: da.Array) -> da.Array:
    """Subtract an offset array from frame data.

    Args:
        data_f: Frame-chunked data with shape (n_frames, n_rows, n_reps, n_cols).
        offset: Offset array with shape (n_rows, n_cols) or (n_rows, n_reps, n_cols).

    Returns:
        Corrected data with the same shape as ``data_f``.

    The offset is broadcast over the frame axis, and over the repetition axis
    when a 2D (row, col) offset is supplied.
    """
    _, n_rows, n_reps, n_cols = data_f.shape
    if offset.ndim == 2:
        if offset.shape != (n_rows, n_cols):
            raise ValueError(
                f"2D offset shape {offset.shape} does not match the data layout "
                f"(n_rows, n_cols) = ({n_rows}, {n_cols})."
            )
        return data_f - offset[None, :, None, :]  # type: ignore[reportUnknownVariableType]
    if offset.ndim == 3:
        if offset.shape != (n_rows, n_reps, n_cols):
            raise ValueError(
                f"3D offset shape {offset.shape} does not match the data layout "
                f"(n_rows, n_reps, n_cols) = ({n_rows}, {n_reps}, {n_cols})."
            )
        return data_f - offset[None, ...]  # type: ignore[reportUnknownVariableType]
    raise ValueError(
        f"Offset must be 2D (n_rows, n_cols) or 3D (n_rows, n_reps, n_cols), "
        f"got {offset.ndim}D array with shape {offset.shape}."
    )


def compute_common_modes(data: da.Array) -> da.Array:
    """Compute the common-mode signal per frame, readout line and repetition.

    Args:
        data: Frame-chunked data with shape (n_frames, n_rows, n_reps, n_cols).

    Returns:
        Common-mode signal with shape (n_frames, n_rows, n_reps): the median
        across the pixel (column) axis, i.e. one value per frame, readout line
        and repetition. ``subtract`` broadcasts this back over the columns.
    """
    return da.median(data, axis=COL)  # type: ignore[reportUnknownMemberType]


def compute_slopes(data: da.Array, *, rep_start: int = 0, rep_step: int = 1) -> da.Array:
    """Compute linear slope of signal versus repetition index.

    Args:
        data: Corrected signals with shape (n_frames, n_rows, n_reps, n_cols).
        rep_start: Repetition index of the first selected repetition
            (``nreps_range.start``).
        rep_step: Stride between consecutive selected repetitions
            (``nreps_range.step``).

    Returns:
        Slopes per pixel with shape (n_frames, n_rows, n_cols).
        Computed by fitting a line to the repetition axis (axis 2) at the
        *actual* repetition indices ``rep_start + i * rep_step``, so a
        ``nreps_range.step != 1`` yields slopes versus the real repetition
        index rather than versus the position in the selected array.
    """
    # shape is (n_frames, n_rows, n_reps, n_cols)
    n = data.shape[REP]  # number of selected repetitions
    x = rep_start + np.arange(n, dtype=np.float64) * rep_step  # plain NumPy, tiny
    x_dev = x - x.mean()  # plain NumPy
    denominator = float((x_dev**2).sum())  # scalar, computed now

    # Multiply along the rep axis, then sum along it;
    # x_dev shape must broadcast to (1, 1, nreps, 1).
    slopes_array: da.Array = (data * x_dev[None, None, :, None]).sum(axis=REP) / denominator  # type: ignore[reportUnknownMemberType]
    return slopes_array


def subtract(data: da.Array, common_modes: da.Array) -> da.Array:
    """Subtract common-mode signal from corrected data.

    Args:
        data: Offset-corrected data with shape (n_frames, n_rows, n_reps, n_cols).
        common_modes: Common-mode signal with shape (n_frames, n_rows, n_reps).

    Returns:
        Common-mode corrected data with same shape as input.
    """
    # common_modes has shape (n_frames, n_rows, n_reps); the trailing None
    # restores the column axis so the subtraction broadcasts per pixel.
    return data - common_modes[:, :, :, None]  # type: ignore[reportUnknownVariableType]


def compute_signals_mean(signals: da.Array) -> da.Array:
    """Compute mean corrected signal per frame and pixel.

    Args:
        signals: Common-mode corrected signals with shape
                 (n_frames, n_rows, n_reps, n_cols).

    Returns:
        Mean signals with shape (n_frames, n_rows, n_cols).
        Computed by averaging across the rep axis (axis 2).
    """
    return da.mean(signals, axis=REP)  # type: ignore[reportUnknownMemberType]


def mask_bad_slopes(
    slopes: da.Array,
    signals: da.Array,
    slope_threshold: float,
) -> da.Array:
    """Mask signal repetitions whose pixel slopes are outliers.

    Computes the median slope and the scaled median absolute deviation
    (MAD * 1.4826) across all pixels and frames. Pixels whose slope
    deviates by more than ``slope_threshold * scaled_MAD`` from the
    median are marked as bad, and all repetitions of those pixels in
    ``signals`` are replaced with ``np.nan``.

    NaN handling: NaN (or infinite) slopes never raise here, as required of
    stages after common-mode correction. The center and MAD are computed over
    the finite slopes only, and a non-finite slope simply never qualifies as
    an outlier. NaNs already present in ``signals`` propagate downstream
    untouched. If no finite slopes exist at all, masking is skipped and
    ``signals`` is returned unchanged (a warning is logged).

    If ``slope_threshold`` is 0, ``signals`` is returned unchanged.

    Args:
        slopes: Linear slopes with shape (n_frames, n_rows, n_cols).
        signals: Corrected signals with shape
                 (n_frames, n_rows, n_reps, n_cols).
        slope_threshold: Multiplier for the scaled-MAD outlier threshold.

    Returns:
        Copy of ``signals`` with outlier pixels masked by ``np.nan``.
    """
    if slope_threshold == 0:
        return signals

    # Slopes is small (frames * rows * cols). Compute median/MAD eagerly to
    # avoid expensive Dask P2P shuffle/rechunk operations from da.median on a
    # flattened array. The actual masking of the full signal stays lazy.
    slopes_np = slopes.compute()  # type: ignore[reportUnknownMemberType]
    finite_slopes = slopes_np[np.isfinite(slopes_np)]
    if finite_slopes.size == 0:
        _logger.warning(
            "mask_bad_slopes: no finite slope values; skipping masking. NaNs in the signals will propagate downstream."
        )
        return signals

    center = float(np.median(finite_slopes))
    scaled_mad = float(np.median(np.abs(finite_slopes - center))) * _MAD_SCALE

    outliers = da.abs(slopes - center) > slope_threshold * scaled_mad  # type: ignore[reportUnknownVariableType]
    # Align the outlier mask with the chunking of the full signal array before
    # broadcasting over the repetition axis. This avoids an implicit Dask
    # rechunk/P2P shuffle when the stored slopes have a different chunk layout
    # than signals_corr.
    outliers = outliers.rechunk((signals.chunks[0], signals.chunks[1], signals.chunks[3]))  # type: ignore[reportUnknownVariableType]
    outliers = outliers[:, :, None, :]

    return da.where(outliers, np.nan, signals)  # type: ignore[reportUnknownVariableType]
