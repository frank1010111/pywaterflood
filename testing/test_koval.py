from __future__ import annotations

import numpy as np
import pytest
from pywaterflood import koval


@pytest.mark.parametrize(
    ("heterogeneity", "viscosity_oil", "viscosity_water", "expected"),
    [
        (2.5, 0.001, 0.001, 2.5),
        (2.0, 0.032, 0.002, 2.0 * 1.22**4),
    ],
)
def test_koval_factor(heterogeneity, viscosity_oil, viscosity_water, expected):
    factor = koval.koval_factor(heterogeneity, viscosity_oil, viscosity_water)
    assert factor == pytest.approx(expected)


@pytest.mark.parametrize(
    ("time_dimensionless", "expected"),
    [(0.0, 0.0), (0.125, 0.0), (0.25, 0.0), (1.0, 2 / 3), (4.0, 1.0), (5.0, 1.0)],
)
def test_fractional_flow(time_dimensionless, expected):
    with np.errstate(divide="raise", invalid="raise"):
        flow = koval.fractional_flow(time_dimensionless, koval_factor=4.0)
    assert flow == pytest.approx(expected)


def test_fractional_flow_time_array():
    times = np.array([0.0, 1 / 9, 0.25, 1.0, 9.0, 10.0])
    with np.errstate(divide="raise", invalid="raise"):
        flow = koval.fractional_flow(times, koval_factor=9.0)
    np.testing.assert_allclose(flow, [0.0, 0.0, 3 / 8, 3 / 4, 1.0, 1.0])


def test_fractional_flow_unit_factor():
    # At t_D = 1, sqrt(K_v) / (sqrt(K_v) + 1) tends to 1/2 as K_v approaches 1.
    times = np.array([0.99, 1.0, 1.01])
    with np.errstate(divide="raise", invalid="raise"):
        flow = koval.fractional_flow(times, koval_factor=1.0)
    np.testing.assert_allclose(flow, [0.0, 0.5, 1.0])


@pytest.mark.parametrize("factor", [-1.0, 0.0, 0.5, np.inf, np.nan])
def test_fractional_flow_rejects_invalid_factor(factor):
    with pytest.raises(ValueError, match="koval_factor"):
        koval.fractional_flow(1.0, koval_factor=factor)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("heterogeneity", 0.0),
        ("viscosity_oil", -1.0),
        ("viscosity_water", 0.0),
        ("viscosity_oil", np.nan),
        ("viscosity_water", np.inf),
    ],
)
def test_invalid_factor_inputs(name, value):
    inputs = {"heterogeneity": 2.0, "viscosity_oil": 1.0, "viscosity_water": 1.0}
    inputs[name] = value
    with pytest.raises(ValueError, match=name):
        koval.koval_factor(**inputs)


@pytest.mark.parametrize("time", [-0.1, np.inf, np.nan])
def test_invalid_time(time):
    with pytest.raises(ValueError, match="time_dimensionless"):
        koval.fractional_flow([0, time], 2.0)


def test_fractional_flow_near_unit_factor():
    factor = np.nextafter(1.0, 2.0)
    assert koval.fractional_flow(1.0, factor) == pytest.approx(0.5)
