"""Shared fixed model definitions for STEW training and tuning."""

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml.training.validation import SEED


def classical_models(extended: bool = False) -> dict:
    """Build the fixed classical settings used by the saved baseline runs."""
    models = {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(solver="lbfgs", max_iter=1000, random_state=SEED)
        ),
    }
    if extended:
        models.update({
            "random_forest": RandomForestClassifier(
                n_estimators=120, max_depth=14, min_samples_leaf=3, n_jobs=4, random_state=SEED
            ),
            "rbf_svm": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale")),
            "hist_gradient_boosting": HistGradientBoostingClassifier(
                max_iter=100, early_stopping=False, random_state=SEED
            ),
        })
    return models
