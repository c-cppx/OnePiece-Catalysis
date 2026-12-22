"""Small, UI-independent regression helpers for DataFrame visualizations."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class LinearRegressionResult:
    """Parameters and fitted values for ``y = slope * x + intercept``."""

    slope: float
    intercept: float
    r_squared: float


@dataclass(frozen=True, slots=True)
class PolynomialRegressionResult:
    """Full-precision coefficients and fit quality for a polynomial model."""

    coefficients: tuple[float, ...]
    order: int
    r_squared: float


def fit_linear_regression(
    x_values: Iterable[float], y_values: Iterable[float]
) -> LinearRegressionResult:
    """Fit finite paired values without rounding the fitted parameters."""
    x = np.asarray(tuple(x_values), dtype=float)
    y = np.asarray(tuple(y_values), dtype=float)
    if x.shape != y.shape:
        raise ValueError("X and Y must contain the same number of values")
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    if len(x) < 2:
        raise ValueError("Linear regression needs at least two finite X/Y pairs")
    if np.unique(x).size < 2:
        raise ValueError("Linear regression needs at least two distinct X values")
    slope, intercept = np.polyfit(x, y, 1)
    prediction = slope * x + intercept
    residual = float(np.sum((y - prediction) ** 2))
    total = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - residual / total if total > 0 else 1.0
    return LinearRegressionResult(
        slope=float(slope),
        intercept=float(intercept),
        r_squared=float(r_squared),
    )


def fit_polynomial_regression(
    x_values: Iterable[float], y_values: Iterable[float], *, order: int = 2
) -> PolynomialRegressionResult:
    """Fit a finite polynomial model without rounding its coefficients."""

    if order < 1:
        raise ValueError("Polynomial regression order must be at least 1")
    x = np.asarray(tuple(x_values), dtype=float)
    y = np.asarray(tuple(y_values), dtype=float)
    if x.shape != y.shape:
        raise ValueError("X and Y must contain the same number of values")
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if len(x) < order + 1:
        raise ValueError(
            f"Order-{order} polynomial regression needs at least {order + 1} pairs"
        )
    if np.unique(x).size < order + 1:
        raise ValueError(
            f"Order-{order} polynomial regression needs at least {order + 1} distinct X values"
        )
    coefficients = np.polyfit(x, y, order)
    prediction = np.polyval(coefficients, x)
    residual = float(np.sum((y - prediction) ** 2))
    total = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - residual / total if total > 0 else 1.0
    return PolynomialRegressionResult(
        coefficients=tuple(float(value) for value in coefficients),
        order=order,
        r_squared=float(r_squared),
    )
