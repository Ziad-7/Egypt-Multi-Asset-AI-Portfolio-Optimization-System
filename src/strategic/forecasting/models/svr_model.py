from __future__ import annotations

import numpy as np
from sklearn.svm import SVR

from .common import ModelRunResult, walk_forward_model_eval


def run_svr(X: np.ndarray, y: np.ndarray, purge_gap: int = 10) -> ModelRunResult:
    return walk_forward_model_eval(
        X=X,
        y=y,
        model_name="svr",
        purge_gap=purge_gap,
        model_factory=lambda: SVR(C=0.1, epsilon=0.05, gamma='scale'),
    )
