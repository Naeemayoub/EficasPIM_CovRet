"""
Random Forest classification model.

Supports binary and multiclass synthetic
abnormal-condition recognition.
"""

import numpy as np

from sklearn.ensemble import RandomForestClassifier


class RandomForestModel:

    def __init__(self, config, task):

        if task not in ("binary", "multiclass"):
            raise ValueError(f"Unknown task: {task}")

        self.task = task
        self.n_classes = 2 if task == "binary" else 7

        settings = config["random_forest"]

        self.model = RandomForestClassifier(
            n_estimators=settings["n_estimators"],
            max_depth=settings["max_depth"],
            min_samples_split=settings["min_samples_split"],
            min_samples_leaf=settings["min_samples_leaf"],
            max_features=settings["max_features"],
            bootstrap=settings["bootstrap"],
            n_jobs=settings["n_jobs"],
            class_weight=settings["class_weight"][task],
            random_state=config["random_seed"],
        )

        self.fitted = False
        self.n_features = None

    def fit(self, X, y):

        X = np.asarray(X)
        y = np.asarray(y)

        if X.ndim != 2 or y.ndim != 1:
            raise ValueError("Invalid training dimensions.")

        if len(X) != len(y) or len(X) == 0:
            raise ValueError("Training alignment failed.")

        if not np.isfinite(X).all():
            raise ValueError(
                "Random Forest requires finite inputs "
                "under the configured preprocessing policy."
            )

        expected = np.arange(self.n_classes)

        if not np.array_equal(np.unique(y), expected):
            raise ValueError(
                "Unexpected Random Forest training classes."
            )

        self.model.fit(X, y)

        self.n_features = X.shape[1]
        self.fitted = True

        return self

    def predict_proba(self, X):

        if not self.fitted:
            raise RuntimeError("Model is not fitted.")

        X = np.asarray(X)

        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError("Unexpected predictor dimensions.")

        if not np.isfinite(X).all():
            raise ValueError("Non-finite prediction inputs.")

        probabilities = self.model.predict_proba(X)

        if probabilities.shape != (len(X), self.n_classes):
            raise RuntimeError("Unexpected probability shape.")

        return probabilities

    def predict(self, X, threshold=0.5):

        probabilities = self.predict_proba(X)

        if self.task == "binary":

            if not 0 <= threshold <= 1:
                raise ValueError("Invalid binary threshold.")

            return (
                probabilities[:, 1] >= threshold
            ).astype(np.int64)

        return np.argmax(
            probabilities, axis=1
        ).astype(np.int64)

    @property
    def feature_importances_(self):

        if not self.fitted:
            raise RuntimeError("Model is not fitted.")

        return self.model.feature_importances_

    @property
    def classes_(self):

        if not self.fitted:
            raise RuntimeError("Model is not fitted.")

        return self.model.classes_