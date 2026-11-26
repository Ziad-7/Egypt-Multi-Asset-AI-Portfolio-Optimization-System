from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from .common import ModelRunResult, walk_forward_model_eval


def run_gbr(X: np.ndarray, y: np.ndarray, purge_gap: int = 10) -> ModelRunResult:
    """Gradient Boosting Regressor — typically outperforms Ridge/RF/SVR on
    small, volatile EM financial datasets due to sequential error correction."""
    return walk_forward_model_eval(
        X=X,
        y=y,
        model_name="gradient_boosting",
        purge_gap=purge_gap,
        model_factory=lambda: GradientBoostingRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_leaf=5,
            random_state=42,
        ),
    )
