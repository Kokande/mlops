"""Расчёт метрик регрессии."""

from numpy.typing import ArrayLike
from sklearn.metrics import root_mean_squared_error


def regression_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """Return RMSE for nonempty one-dimensional inputs of equal length.

    The input arrays or lists are not modified.
    """
    return {"rmse": float(root_mean_squared_error(y_true, y_pred))}
