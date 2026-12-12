"""Fit, evaluate and persist the same feature mapping used during inference."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression

from .data import FEATURES, PICKUP, prepare_features, prepare_training_data
from .metrics import regression_metrics


def train_model(train_df, validation_df):
    train = prepare_training_data(train_df)
    validation = prepare_training_data(validation_df)
    if train.empty or validation.empty:
        raise ValueError("Training and validation must each contain eligible rows")
    if train[PICKUP].max() >= validation[PICKUP].min():
        raise ValueError(
            "Temporal split: validation must be strictly later than training"
        )
    vectorizer = DictVectorizer(sparse=True)
    x_train = vectorizer.fit_transform(prepare_features(train))
    x_validation = vectorizer.transform(prepare_features(validation))
    model = LinearRegression()
    model.fit(x_train, train.duration.to_numpy())
    bundle = {
        "format_version": 1,
        "features": list(FEATURES),
        "vectorizer": vectorizer,
        "model": model,
        "sklearn_version": sklearn.__version__,
    }
    metrics = {
        "train_rows": len(train),
        "validation_rows": len(validation),
        "train_dropped": len(train_df) - len(train),
        "validation_dropped": len(validation_df) - len(validation),
        "feature_count": x_train.shape[1],
        "baseline_mean_minutes": float(train.duration.mean()),
        "baseline_rmse": regression_metrics(
            validation.duration, np.full(len(validation), train.duration.mean())
        )["rmse"],
        "train_rmse": regression_metrics(train.duration, model.predict(x_train))[
            "rmse"
        ],
        "validation_rmse": regression_metrics(
            validation.duration, model.predict(x_validation)
        )["rmse"],
    }
    return bundle, metrics


def predict(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    """Predict trip durations using a fitted vectorizer and model.

    Args:
        bundle: Dictionary returned by ``train_model`` or ``load_model``.
            Contains a fitted ``vectorizer`` (DictVectorizer), a fitted
            ``model`` (LinearRegression), and the metadata ``format_version``,
            ``features`` and ``sklearn_version``. Prediction uses the fitted
            objects without refitting the vectorizer.
        frame: Request table with ``PULocationID`` and ``DOLocationID``.
            Zone IDs must be integers from 1 to 265, explicit -1, or missing
            values (treated as -1). Neither the target ``duration`` nor trip
            timestamps are required. The input table is unchanged.

    Returns:
        A one-dimensional float array of predicted durations in minutes.
        The number and order of rows are preserved. An empty input with
        the required columns returns an empty array.

    Raises:
        ValueError: If required columns are missing, column names are
            duplicated, or zone IDs are boolean, nonnumeric, nonfinite,
            fractional, or outside 1..265 and -1. Also raised if the model
            returns nonfinite predictions or a shape other than
            ``(len(frame),)``.
    """
    records = prepare_features(frame)
    if not records:
        return np.empty(0, dtype=float)
    features = bundle["vectorizer"].transform(records)
    result = np.asarray(bundle["model"].predict(features), dtype=float)
    if result.shape != (len(frame),) or not np.isfinite(result).all():
        raise ValueError("Model returned invalid predictions")
    return result


def save_model(bundle, path):
    """Write a locally trained model without overwriting an existing file."""
    with Path(path).open("xb") as stream:
        pickle.dump(bundle, stream, protocol=pickle.HIGHEST_PROTOCOL)


def load_model(path):
    """TRUSTED local files ONLY: pickle can execute arbitrary code on load.

    The checks below detect accidental incompatibility, not malicious pickle.
    """
    with Path(path).open("rb") as stream:
        bundle = pickle.load(stream)
    if not isinstance(bundle, dict) or bundle.get("format_version") != 1:
        raise ValueError("Unsupported model bundle")
    if bundle.get("features") != list(FEATURES):
        raise ValueError("Incompatible feature schema")
    if bundle.get("sklearn_version") != sklearn.__version__:
        raise ValueError("Use the same scikit-learn version as training")
    return bundle
