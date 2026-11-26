from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge

from .common import ModelRunResult, walk_forward_model_eval


def run_ridge(X: np.ndarray, y: np.ndarray, purge_gap: int = 10) -> ModelRunResult:
    return walk_forward_model_eval(
        X=X,
        y=y,
        model_name="ridge",
        purge_gap=purge_gap,
        model_factory=lambda: Ridge(alpha=0.1, random_state=7),
    )
