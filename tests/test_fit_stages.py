"""Tests for apantias.pipelines.fit_stages."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from apantias.fitting import ParamSpec
from apantias.pipelines.fit_stages import make_pixel_fit_stage
from apantias.pipelines.standard import PipelineStage

_FAKE_PARAM_SPEC = ParamSpec(
    names=("mean_scaled", "std", "converged"),
    descriptions=("scaled mean", "standard deviation", "converged flag"),
)


def _fake_fit(data: npt.NDArray[np.float64], scale: float, *, offset: float = 0.0) -> npt.NDArray[np.float64]:
    return np.array([data.mean() * scale + offset, data.std(), 1.0], dtype=np.float64)


def test_make_pixel_fit_stage_returns_fully_configured_stage() -> None:
    """The factory wires up the compute function, attrs and archive metadata."""
    stage = make_pixel_fit_stage(
        "my_fit",
        _fake_fit,
        _FAKE_PARAM_SPEC,
        description="My custom fit",
        archive_chunks=(3, 4, _FAKE_PARAM_SPEC.n_params),
        func_args=(2.0,),
        func_kwargs={"offset": 1.0},
    )

    assert isinstance(stage, PipelineStage)
    assert stage.name == "my_fit"
    assert stage.output_name == "my_fit"
    assert stage.inputs == ["signals"]
    assert stage.is_archived is True
    assert stage.description == "My custom fit"
    assert stage.attrs == _FAKE_PARAM_SPEC.to_attrs()
    assert stage.archive_chunks == (3, 4, _FAKE_PARAM_SPEC.n_params)


def test_make_pixel_fit_stage_uses_default_description() -> None:
    """When no description is given, the factory provides a default."""
    stage = make_pixel_fit_stage("other_fit", _fake_fit, _FAKE_PARAM_SPEC)

    assert stage.description == "Per-pixel other_fit fit"


def test_make_pixel_fit_stage_can_read_from_non_signals_input() -> None:
    """The input_name argument changes the upstream dependency."""
    stage = make_pixel_fit_stage(
        "refit",
        _fake_fit,
        _FAKE_PARAM_SPEC,
        input_name="some_upstream",
        is_archived=False,
    )

    assert stage.inputs == ["some_upstream"]
    assert stage.is_archived is False
