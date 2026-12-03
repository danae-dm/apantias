"""Tests for apantias.plot.plotting."""

# matplotlib ships partially-typed stubs; relax the strict unknown checks here.
# pyright: reportUnknownMemberType=false

from collections.abc import Iterator

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from apantias.plot.plotting import (
    DefaultPlotDesign,
    get_plot_design,
    histogram,
    reset_plot_design,
    set_plot_design,
)

plt.switch_backend("Agg")


@pytest.fixture(autouse=True)
def _reset_design() -> Iterator[None]:
    """Keep the global plot design from leaking between tests."""
    reset_plot_design()
    yield
    reset_plot_design()
    plt.close("all")


def test_histogram_returns_figure_and_axes() -> None:
    fig, ax = histogram(np.arange(50, dtype=np.float64), bins=5)
    assert isinstance(fig, Figure)
    assert isinstance(ax, Axes)
    assert ax.get_xlabel() == "Value"
    assert ax.get_ylabel() == "Count"


def test_histogram_density_uses_density_ylabel() -> None:
    _, ax = histogram(np.arange(50, dtype=np.float64), bins=5, density=True)
    assert ax.get_ylabel() == "Density"


def test_histogram_rejects_non_1d_data() -> None:
    with pytest.raises(ValueError, match="1D"):
        histogram(np.zeros((2, 2), dtype=np.float64), bins=2)


def test_histogram_reuses_supplied_axes() -> None:
    fig, ax = plt.subplots()
    out_fig, out_ax = histogram(np.arange(10, dtype=np.float64), bins=2, ax=ax)
    assert out_ax is ax
    assert out_fig is fig


def test_histogram_with_label_adds_legend() -> None:
    _, ax = histogram(np.arange(10, dtype=np.float64), bins=2, label="data")
    assert ax.get_legend() is not None


def test_set_get_reset_plot_design() -> None:
    custom = DefaultPlotDesign()
    set_plot_design(custom)
    assert get_plot_design() is custom

    # A callable design factory is invoked lazily.
    set_plot_design(lambda: DefaultPlotDesign())
    assert isinstance(get_plot_design(), DefaultPlotDesign)

    reset_plot_design()
    assert isinstance(get_plot_design(), DefaultPlotDesign)
