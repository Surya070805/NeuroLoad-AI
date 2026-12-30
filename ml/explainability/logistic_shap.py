"""Interventional SHAP values for the fitted STEW logistic-regression pipeline."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ml.features.epoch_features import FEATURE_NAMES, epoch_features


class LogisticShap:
    """Explain the saved model in class 1 log-odds using development-set means."""

    def __init__(self, pipeline: Pipeline, development_epochs: int) -> None:
        import shap

        if not isinstance(pipeline, Pipeline) or len(pipeline.steps) != 2:
            raise ValueError("Expected the fitted STEW StandardScaler and LogisticRegression pipeline")
        scaler, model = (step for _, step in pipeline.steps)
        if (
            not isinstance(scaler, StandardScaler)
            or not isinstance(model, LogisticRegression)
            or not scaler.with_mean
            or not scaler.with_std
            or scaler.n_features_in_ != len(FEATURE_NAMES)
            or np.shape(scaler.n_samples_seen_) != ()
            or int(scaler.n_samples_seen_) != development_epochs
            or not np.array_equal(model.classes_, [0, 1])
        ):
            raise ValueError("Logistic-regression checkpoint does not match the STEW feature schema")
        self.pipeline = pipeline
        self.scaler = scaler
        self.model = model
        # An affine score with the independent masker only depends on background means.
        # The scaler fitted on development epochs maps those means to zero.
        background = scaler.transform(scaler.mean_[None, :])
        self.explainer = shap.LinearExplainer(model, shap.maskers.Independent(background))

    def contributions(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return signed values, reference score and explained score for each row."""
        scaled = self.scaler.transform(features)
        explanation = self.explainer(scaled)
        values = np.asarray(explanation.values)
        base = np.asarray(explanation.base_values).reshape(-1)
        log_odds = self.model.decision_function(scaled)
        if (
            values.shape != scaled.shape
            or base.shape != log_odds.shape
            or not np.allclose(base + values.sum(axis=1), log_odds, rtol=0, atol=1e-9)
        ):
            raise ValueError("SHAP contributions did not reconstruct the logistic-regression score")
        return values, base, log_odds

    def global_importance(
        self, signal: np.ndarray, labels: np.ndarray, rows: np.ndarray, expected_accuracy: float,
    ) -> list[dict]:
        """Rank features by mean absolute SHAP value over held-out epochs."""
        totals = np.zeros(len(FEATURE_NAMES))
        correct = 0
        with threadpool_limits(limits=1):
            for start in range(0, len(rows), 256):
                batch = rows[start:start + 256]
                features = epoch_features(signal[batch])
                values, _, log_odds = self.contributions(features)
                totals += np.abs(values).sum(axis=0)
                correct += np.count_nonzero((log_odds > 0) == labels[batch])
        if not np.isclose(correct / len(rows), expected_accuracy, rtol=0, atol=1e-12):
            raise ValueError("Logistic-regression checkpoint does not reproduce the reported accuracy")
        importance = totals / len(rows)
        return [
            {"feature": FEATURE_NAMES[index], "mean_abs_shap": float(importance[index])}
            for index in np.argsort(-importance, kind="stable")
        ]

    def explain_epoch(self, epoch: np.ndarray) -> dict:
        """Explain logistic regression's prediction for a captured EEG epoch."""
        features = epoch_features(epoch[None])
        values, base, log_odds = self.contributions(features)
        return {
            "prediction": int(self.pipeline.predict(features)[0]),
            "class_one_probability": float(self.pipeline.predict_proba(features)[0, 1]),
            "base_log_odds": float(base[0]),
            "log_odds": float(log_odds[0]),
            "contributions": [
                {"feature": FEATURE_NAMES[index], "shap": float(values[0, index])}
                for index in np.argsort(-np.abs(values[0]), kind="stable")
            ],
        }
