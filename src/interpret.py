import matplotlib.pyplot as plt
import numpy as np
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from pathlib import Path
from typing import List

FIG_DIR = Path(__file__).parents[1] / "figures"
FIG_DIR.mkdir(exist_ok=True)

def _get_transformed_feature_names(pipeline, raw_feature_names: List[str]):
    """
    Try to get final feature names from preprocessor; if unavailable, fallback to raw names.
    """
    try:
        pre = pipeline.named_steps["preprocessor"]
        names = pre.get_feature_names_out()
        return np.array(names, dtype=object)
    except Exception:
        return np.array(raw_feature_names, dtype=object)


def model_importance(pipeline, raw_feature_names: List[str]):
    """
    Plot model.feature_importances_ aligned with transformed feature names.
    """
    model = pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        print("Model does not have feature_importances_. Skipping.")
        return

    feature_names = _get_transformed_feature_names(pipeline, raw_feature_names)
    importances = model.feature_importances_

    n = min(len(feature_names), len(importances))
    idx = np.argsort(importances)[::-1][:n]

    plt.figure(figsize=(8, 6))
    plt.barh(feature_names[idx], importances[idx])
    plt.xlabel("Importance")
    plt.title("Model Feature Importance")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "model_feature_importance.png")
    plt.show()
    plt.close()


def perm_importance(pipeline, X_test, y_test, raw_feature_names: List[str]):
    """
    Compute permutation importance and plot boxplots aligned to transformed names.
    """
    feature_names = _get_transformed_feature_names(pipeline, raw_feature_names)
    r = permutation_importance(pipeline, X_test, y_test, n_repeats=20, random_state=42)

    n = min(r.importances.shape[0], len(feature_names))
    means = r.importances_mean[:n]
    idx = np.argsort(means)[::-1]

    data = [r.importances[i] for i in idx]
    labels = feature_names[idx]

    plt.figure(figsize=(8, 6))
    plt.boxplot(data, vert=False, labels=labels)
    plt.title("Permutation Importance (decrease in score)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "permutation_importance.png")
    plt.show()
    plt.close()


def pdp_ice(pipeline, X_test, features: List[str]):
    """
    Plot PDP + ICE for given original (raw) feature names. Pipeline handles transforms.
    """
    # Convert features to float if integer
    X_test = X_test.copy()
    for f in features:
        if np.issubdtype(X_test[f].dtype, np.integer):
            X_test[f] = X_test[f].astype(float)

    PartialDependenceDisplay.from_estimator(pipeline, X_test, features, kind="both")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "pdp_ice.png")
    plt.show()
    plt.close()
