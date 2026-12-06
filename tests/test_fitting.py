"""Tests for apantias.fitting."""

import numpy as np
import numpy.typing as npt
import pytest

from apantias.fitting.gaussian_mixture import (
    evaluate_pdf,
    fit_three_gaussian_mixture,
    fit_to_pixel_params,
    get_fitted_parameters,
    log_likelihood,
)


def _make_three_gaussian_data(
    n: int = 5000,
    weights: tuple[float, float, float] = (0.3, 0.3, 0.4),
    means: tuple[float, float, float] = (-2.0, 0.0, 2.0),
    sigma: float = 0.5,
    seed: int = 42,
) -> npt.NDArray[np.float64]:
    """Generate a sample from a 3-Gaussian mixture model."""
    rng = np.random.default_rng(seed)
    components = rng.choice(3, size=n, p=list(weights))
    locs = np.array(means)
    data = rng.normal(locs[components], sigma, size=n)
    return data.astype(np.float64)


def test_fit_three_gaussian_mixture_recovers_parameters() -> None:
    """The fit should approximately recover the true mixture parameters."""
    data = _make_three_gaussian_data()

    result = fit_three_gaussian_mixture(data)

    assert result["success"] is True
    params = np.asarray(result["params"], dtype=np.float64)
    # Parameter order: [w1, w2, mu1, mu_spacing, sigma]
    assert params[0] == pytest.approx(0.3, abs=0.15)
    assert params[1] == pytest.approx(0.3, abs=0.15)
    assert params[2] == pytest.approx(-2.0, abs=0.3)
    assert params[3] == pytest.approx(2.0, abs=0.3)
    assert params[4] == pytest.approx(0.5, abs=0.15)


def test_fit_three_gaussian_mixture_ignores_nan_values() -> None:
    """NaN values in the input should be dropped before fitting."""
    data = _make_three_gaussian_data()
    data_with_nans = data.copy()
    data_with_nans[::2] = np.nan

    result = fit_three_gaussian_mixture(data_with_nans)

    assert result["success"] is True
    assert np.all(np.isfinite(np.asarray(result["params"], dtype=np.float64)))


def test_fit_three_gaussian_mixture_rejects_too_few_finite_values() -> None:
    """All-NaN input should raise a clear error."""
    data = np.full(100, np.nan, dtype=np.float64)

    with pytest.raises(ValueError, match="finite data points"):
        fit_three_gaussian_mixture(data)


def test_fit_to_pixel_params_returns_flat_array() -> None:
    """fit_to_pixel_params returns the 8 expected parameters."""
    data = _make_three_gaussian_data()

    params = fit_to_pixel_params(data)

    assert params.shape == (8,)
    assert params.dtype == np.float64
    assert np.all(np.isfinite(params))
    # Order: [w1, w2, w3, mu1, mu2, mu3, sigma, converged]
    assert params[0] + params[1] + params[2] == pytest.approx(1.0, abs=0.05)
    assert params[-1] == 1.0  # converged


def test_fit_to_pixel_params_ignores_nan_values() -> None:
    """NaN values are dropped and the fit still succeeds."""
    data = _make_three_gaussian_data()
    data[::3] = np.nan

    params = fit_to_pixel_params(data)

    assert params.shape == (8,)
    assert np.all(np.isfinite(params))
    assert params[-1] == 1.0


def test_fit_to_pixel_params_returns_nan_for_all_nan_input() -> None:
    """All-NaN input returns NaN parameters (and converged=0) instead of raising."""
    data = np.full(100, np.nan, dtype=np.float64)

    params = fit_to_pixel_params(data)

    assert params.shape == (8,)
    assert np.all(np.isnan(params[:-1]))
    assert params[-1] == 0.0


def test_fit_to_pixel_params_returns_nan_for_insufficient_data() -> None:
    """Too few finite values returns NaN parameters (and converged=0) instead of raising."""
    data = np.array([1.0, 2.0, np.nan, np.nan], dtype=np.float64)

    params = fit_to_pixel_params(data)

    assert params.shape == (8,)
    assert np.all(np.isnan(params[:-1]))
    assert params[-1] == 0.0


def test_log_likelihood_returns_inf_for_invalid_params() -> None:
    """Invalid parameter vectors must return inf (a barrier for the optimizer)."""
    data = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    # sigma <= 0
    assert log_likelihood(np.array([0.3, 0.3, 0.0, 1.0, 0.0]), data) == np.inf
    # spacing <= 0
    assert log_likelihood(np.array([0.3, 0.3, 0.0, 0.0, 0.5]), data) == np.inf
    # weights sum above one
    assert log_likelihood(np.array([0.6, 0.5, 0.0, 1.0, 0.5]), data) == np.inf
    # non-finite parameter
    assert log_likelihood(np.array([0.3, 0.3, 0.0, 1.0, np.nan]), data) == np.inf


def test_log_likelihood_finite_for_valid_params() -> None:
    data = _make_three_gaussian_data(n=200)
    value = log_likelihood(np.array([0.3, 0.3, -2.0, 2.0, 0.5]), data)
    assert np.isfinite(value)


def test_get_fitted_parameters_mapping() -> None:
    """Raw parameters are expanded to weights, equidistant means and sigma."""
    params = np.array([0.2, 0.3, 1.0, 2.0, 0.5], dtype=np.float64)

    out = get_fitted_parameters(params)

    assert out["weights"] == pytest.approx([0.2, 0.3, 0.5])
    assert out["means"] == pytest.approx([1.0, 3.0, 5.0])
    assert out["sigma"] == pytest.approx(0.5)
    assert out["spacing"] == pytest.approx(2.0)


def test_evaluate_pdf_integrates_to_one() -> None:
    """The mixture PDF is normalised, so it integrates to ~1 over the line."""
    params = np.array([0.3, 0.3, 0.0, 2.0, 0.5], dtype=np.float64)
    x = np.linspace(-10.0, 10.0, 200_001)
    density = evaluate_pdf(x, params)

    integral = float(np.sum(density) * (x[1] - x[0]))
    assert integral == pytest.approx(1.0, abs=1e-3)
