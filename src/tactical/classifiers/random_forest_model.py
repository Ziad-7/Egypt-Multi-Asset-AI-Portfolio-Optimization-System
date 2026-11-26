from sklearn.ensemble import RandomForestClassifier

def build_random_forest_model() -> RandomForestClassifier:
    """Build a Random Forest classifier for tactical modeling.
    
    Acts as a robust tree-based ensemble substitute when XGBoost is 
    unavailable. Heavily regularized (max_depth=3, min_samples_leaf=15)
    to prevent overfitting on daily financial noise.
    """
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=12,
        max_features="sqrt",
        random_state=42,
        class_weight="balanced"
    )
