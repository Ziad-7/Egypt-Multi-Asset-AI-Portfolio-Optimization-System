from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from .common import ModelRunResult, walk_forward_model_eval


def run_random_forest(X: np.ndarray, y: np.ndarray, purge_gap: int = 10) -> ModelRunResult:
    return walk_forward_model_eval(
        X=X,
        y=y,
        model_name="random_forest",
        purge_gap=purge_gap,
        model_factory=lambda: RandomForestRegressor(
            n_estimators=300,
            max_depth=3,
            min_samples_leaf=5,
            max_features=0.6,
            random_state=42,
        ),
    )
