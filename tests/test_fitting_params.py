"""Tests for apantias.fitting.params.ParamSpec and the GMM parameter labels."""

from __future__ import annotations

import pytest

from apantias.fitting import GMM_PARAM_SPEC, ParamSpec, fit_to_pixel_params


def test_param_spec_n_params() -> None:
    spec = ParamSpec(names=("a", "b", "c"))
    assert spec.n_params == 3


def test_param_spec_to_attrs_minimal() -> None:
    spec = ParamSpec(names=("a", "b"))
    assert spec.to_attrs() == {"param_names": ["a", "b"]}


def test_param_spec_to_attrs_full() -> None:
    spec = ParamSpec(names=("a",), units=("V",), descriptions=("voltage",))
    assert spec.to_attrs() == {
        "param_names": ["a"],
        "param_units": ["V"],
        "param_descriptions": ["voltage"],
    }


def test_param_spec_rejects_empty_names() -> None:
    with pytest.raises(ValueError, match="at least one parameter"):
        ParamSpec(names=())


def test_param_spec_rejects_duplicate_names() -> None:
    with pytest.raises(ValueError, match="unique"):
        ParamSpec(names=("a", "a"))


def test_param_spec_rejects_mismatched_units() -> None:
    with pytest.raises(ValueError, match="units has 1 entries, expected 2"):
        ParamSpec(names=("a", "b"), units=("V",))


def test_param_spec_rejects_mismatched_descriptions() -> None:
    with pytest.raises(ValueError, match="descriptions has 3 entries, expected 2"):
        ParamSpec(names=("a", "b"), descriptions=("x", "y", "z"))


def test_gmm_param_spec_matches_fit_output_length() -> None:
    """The spec's length must match the vector the fit actually returns."""
    import numpy as np

    params = fit_to_pixel_params(np.arange(20, dtype=np.float64))
    assert params.shape == (GMM_PARAM_SPEC.n_params,)


def test_gmm_param_spec_names() -> None:
    assert GMM_PARAM_SPEC.n_params == 8
    assert GMM_PARAM_SPEC.names == ("w1", "w2", "w3", "mu1", "mu2", "mu3", "sigma", "converged")
    assert len(GMM_PARAM_SPEC.descriptions) == 8
