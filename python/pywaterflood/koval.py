"""Predict the fraction of water in produced liquid with the Koval model."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray


def koval_factor(heterogeneity: float, viscosity_oil: float, viscosity_water: float) -> float:
    r"""Calculate the Koval factor from reservoir heterogeneity and fluid viscosities.

    The effective viscosity ratio :math:`E` combines with the heterogeneity
    factor :math:`H_k` to give the dimensionless Koval factor

    .. math::

        K_v = H_k E = H_k \left[0.78 + 0.22
        \left(\frac{\mu_o}{\mu_w}\right)^{1/4}\right]^4.

    Parameters
    ----------
    heterogeneity : float
        Dimensionless heterogeneity factor, :math:`H_k`.
    viscosity_oil : float
        Dynamic viscosity of oil, in the same units as the water viscosity.
    viscosity_water : float
        Dynamic viscosity of water, in the same units as the oil viscosity.

    Returns
    -------
    float
        Koval factor. Values below one fall outside the range supported by
        :func:`fractional_flow`.

    Raises
    ------
    ValueError
        If any input is nonpositive or nonfinite.

    Examples
    --------
    With equal viscosities, the Koval factor equals the heterogeneity factor.

    >>> koval_factor(2.5, 0.001, 0.001)
    2.5
    """
    for name, value in (
        ("heterogeneity", heterogeneity),
        ("viscosity_oil", viscosity_oil),
        ("viscosity_water", viscosity_water),
    ):
        if not math.isfinite(value) or value <= 0:
            msg = f"{name} must be finite and positive"
            raise ValueError(msg)
    return heterogeneity * (0.78 + 0.22 * (viscosity_oil / viscosity_water) ** 0.25) ** 4


def fractional_flow(
    time_dimensionless: ArrayLike, koval_factor: float
) -> float | NDArray[np.float64]:
    r"""Calculate water cut as a function of dimensionless injection time.

    For :math:`K_v > 1`, water breaks through at :math:`t_D = 1/K_v`.
    The water fraction then increases until all produced liquid is water.

    .. math::

        f_w = \begin{cases}
            0 & t_D \le 1/K_v, \\
            \dfrac{K_v - \sqrt{K_v/t_D}}{K_v - 1} & 1/K_v < t_D < K_v, \\
            1 & t_D \ge K_v.
        \end{cases}

    At :math:`K_v = 1`, the transition becomes a step at :math:`t_D = 1`.
    The value at the step is 0.5, the limit as :math:`K_v` approaches one
    from above at fixed :math:`t_D = 1`.

    Parameters
    ----------
    time_dimensionless : float or array_like
        Cumulative injected volume divided by pore volume, :math:`t_D`.
        Each time must be finite and nonnegative.
    koval_factor : float
        Dimensionless :math:`K_v`, as calculated by :func:`koval_factor`.
        Must be finite and at least one.

    Returns
    -------
    float or numpy.ndarray
        Fraction of produced liquid that is water, from zero to one.
        Array inputs preserve their shape.

    Raises
    ------
    ValueError
        If a time or the Koval factor is outside its supported range.

    Examples
    --------
    >>> factor = koval_factor(4.0, 1.0, 1.0)
    >>> fractional_flow([0, 0.25, 1, 4], factor).round(3).tolist()
    [0.0, 0.0, 0.667, 1.0]
    """
    if not math.isfinite(koval_factor) or koval_factor < 1:
        msg = "koval_factor must be finite and at least one"
        raise ValueError(msg)
    time = np.asarray(time_dimensionless, dtype=float)
    if not np.all(np.isfinite(time)) or np.any(time < 0):
        msg = "time_dimensionless must be finite and nonnegative"
        raise ValueError(msg)

    if koval_factor == 1:
        flow = np.heaviside(time - 1, 0.5)
    else:
        flow = np.zeros_like(time)
        flow[time >= koval_factor] = 1
        transition = (time > 1 / koval_factor) & (time < koval_factor)
        # Rationalize the numerator to avoid cancellation near unit Koval factors.
        t = time[transition]
        excess = koval_factor - 1
        flow[transition] = (1 + (t - 1) / (t * excess)) / (1 + np.sqrt(1 / t / koval_factor))
    return flow.item() if time.ndim == 0 else flow
