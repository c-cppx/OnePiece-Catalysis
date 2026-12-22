from __future__ import annotations

import pytest

from onepiece.regression import fit_linear_regression, fit_polynomial_regression


def test_linear_regression_returns_full_precision_parameters() -> None:
    result = fit_linear_regression([1.0, 2.0, 3.0], [3.0, 5.0, 7.0])

    assert result.slope == pytest.approx(2.0)
    assert result.intercept == pytest.approx(1.0)
    assert result.r_squared == pytest.approx(1.0)


def test_linear_regression_rejects_constant_x() -> None:
    with pytest.raises(ValueError, match="distinct X"):
        fit_linear_regression([1.0, 1.0], [2.0, 3.0])


def test_second_order_polynomial_regression_returns_full_precision_model() -> None:
    result = fit_polynomial_regression(
        [-2.0, -1.0, 0.0, 1.0, 2.0],
        [9.0, 4.0, 1.0, 0.0, 1.0],
        order=2,
    )

    assert result.order == 2
    assert result.coefficients == pytest.approx((1.0, -2.0, 1.0))
    assert result.r_squared == pytest.approx(1.0)
