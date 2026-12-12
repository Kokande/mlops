"""Independent, hand-calculated examples for regression metrics."""

import math

import numpy as np
import pytest

from taxi_duration import metrics


@pytest.mark.parametrize(
    ("y_true", "y_pred", "expected"),
    [
        ([1, 3], [2, 2], 1.0),
        ([2, 5], [2, 5], 0.0),
        # Mean squared error is (0 + 16) / 2 = 8; RMSE is sqrt(8).
        (np.array([0, 0]), np.array([0, 4]), math.sqrt(8)),
    ],
    ids=["unit-error", "perfect-predictions", "root-not-mean-squared-error"],
)
def test_regression_metrics(y_true, y_pred, expected):
    true_before = y_true.copy()
    pred_before = y_pred.copy()

    actual = metrics.regression_metrics(y_true, y_pred)

    assert actual == pytest.approx({"rmse": expected})
    assert type(actual["rmse"]) is float
    np.testing.assert_array_equal(y_true, true_before)
    np.testing.assert_array_equal(y_pred, pred_before)
