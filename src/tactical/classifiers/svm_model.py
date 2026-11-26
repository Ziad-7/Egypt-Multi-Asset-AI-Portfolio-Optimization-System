from __future__ import annotations

from sklearn.svm import SVC

def build_svm_model() -> SVC:
    return SVC(kernel="rbf", C=1.2, gamma="scale", probability=True, class_weight="balanced", random_state=42)
