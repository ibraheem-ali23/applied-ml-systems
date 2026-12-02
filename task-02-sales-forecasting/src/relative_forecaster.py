"""Scale-free forecasting wrapper.

Stores differ a lot in size, and tree models cannot extrapolate raw dollar values.
``RelativeForecaster`` therefore divides the target and every level feature (lags,
rolling means / stds) by a reference level and multiplies the forecast back:

    forecast = model(features / reference) * reference

The reference is the mean of the previous 13 weeks (``roll_mean_13``), which only
contains past sales, so the transformation stays strictly causal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone

LEVEL_PREFIXES = ("lag_", "roll_mean_", "roll_std_")


class RelativeForecaster(RegressorMixin, BaseEstimator):
    """Fit ``estimator`` on target and level features expressed relative to ``reference_column``."""

    def __init__(self, estimator, reference_column: str = "roll_mean_13"):
        self.estimator = estimator
        self.reference_column = reference_column

    def _reference(self, X: pd.DataFrame) -> np.ndarray:
        reference = X[self.reference_column].to_numpy(dtype=float)
        if not np.all(reference > 0):
            raise ValueError(f"'{self.reference_column}' must be positive and present for every row.")
        return reference

    def _relative_features(self, X: pd.DataFrame, reference: np.ndarray) -> pd.DataFrame:
        level_columns = [column for column in X.columns if column.startswith(LEVEL_PREFIXES)]
        scaled = X.copy()
        scaled[level_columns] = X[level_columns].div(reference, axis=0)
        return scaled

    def fit(self, X: pd.DataFrame, y) -> "RelativeForecaster":
        reference = self._reference(X)
        self.estimator_ = clone(self.estimator).fit(self._relative_features(X, reference), np.asarray(y, dtype=float) / reference)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        reference = self._reference(X)
        return self.estimator_.predict(self._relative_features(X, reference)) * reference