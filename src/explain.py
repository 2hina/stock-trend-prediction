"""Phase 8 - Model explainability."""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

import config


def builtin_importance(model, feature_names) -> pd.Series | None:
    clf = model.named_steps["clf"] if hasattr(model, "named_steps") else model
    if hasattr(clf, "feature_importances_"):
        vals = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        vals = np.abs(clf.coef_[0])
    else:
        return None
    return pd.Series(vals, index=feature_names).sort_values(ascending=False)


def permutation_importances(model, X_test, y_test, n_repeats=10) -> pd.DataFrame:
    """Model-agnostic: drop in ROC-AUC when one feature is shuffled (works for SVM too)."""
    r = permutation_importance(model, X_test, y_test, scoring="roc_auc", n_repeats=n_repeats,
                               random_state=config.RANDOM_STATE, n_jobs=1)
    return (pd.DataFrame({"feature": X_test.columns, "importance": r.importances_mean, "std": r.importances_std})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def shap_summary_png(model, X_sample: pd.DataFrame, path) -> bool:
    """SHAP beeswarm for tree models. Returns False if shap is missing or fails."""
    try:
        import matplotlib.pyplot as plt
        import shap

        clf = model.named_steps["clf"]
        if not hasattr(clf, "feature_importances_"):
            return False
        vals = shap.TreeExplainer(clf).shap_values(X_sample)
        if isinstance(vals, list):
            vals = vals[1]
        vals = np.asarray(vals)
        if vals.ndim == 3:
            vals = vals[:, :, 1]
        plt.figure()
        shap.summary_plot(vals, X_sample, show=False)
        plt.tight_layout()
        plt.savefig(path, dpi=140, bbox_inches="tight")
        plt.close()
        return True
    except Exception as e:  # explainability must never crash training
        print(f"[shap] skipped: {e}")
        return False
