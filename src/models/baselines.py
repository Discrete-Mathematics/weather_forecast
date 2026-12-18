"""Reference models used in the experimental comparison."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor


class PersistenceBaseline:
    """Repeat the last observed day across the 7-day horizon."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> "PersistenceBaseline":
        return self

    def predict(self, x: np.ndarray, target_index: list[int], horizon: int = 7) -> np.ndarray:
        last = x[:, -1, target_index]
        return np.repeat(last[:, None, :], horizon, axis=1)


class RidgeBaseline:
    def __init__(self, alpha: float = 1.0) -> None:
        self.model = MultiOutputRegressor(Ridge(alpha=alpha))
        self.horizon = 7
        self.n_targets = 0

    def fit(self, x: np.ndarray, y: np.ndarray) -> "RidgeBaseline":
        self.horizon, self.n_targets = y.shape[1], y.shape[2]
        flat_x = x.reshape(x.shape[0], -1)
        flat_y = y.reshape(y.shape[0], -1)
        self.model.fit(flat_x, flat_y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        pred = self.model.predict(x.reshape(x.shape[0], -1))
        return pred.reshape(x.shape[0], self.horizon, self.n_targets)
