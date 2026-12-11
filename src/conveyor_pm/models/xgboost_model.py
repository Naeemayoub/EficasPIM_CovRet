"""
XGBoost classification model.

Preserves native missing-value handling and applies
training-derived multiclass sample weights.
"""

import numpy as np

from xgboost import XGBClassifier

from .model_preprocessing import balanced_sample_weights


class XGBoostModel:

    def __init__(self, config, task):

        if task not in ("binary", "multiclass"):
            raise ValueError(f"Unknown task: {task}")

        self.task = task
        self.n_classes = 2 if task == "binary" else 7

        settings = config["xgboost"]

        self.use_balanced_weights = (
            task == "multiclass"
            and settings["balanced_multiclass_sample_weights"]
        )

        parameters = {
            "n_estimators": settings["n_estimators"],
            "max_depth": settings["max_depth"],
            "learning_rate": settings["learning_rate"],
            "min_child_weight": settings["min_child_weight"],
            "subsample": settings["subsample"],
            "colsample_bytree": settings["colsample_bytree"],
            "reg_alpha": settings["reg_alpha"],
            "reg_lambda": settings["reg_lambda"],
            "tree_method": settings["tree_method"],
            "n_jobs": settings["n_jobs"],
            "random_state": config["random_seed"],
            "missing": np.nan,
            "verbosity": 0,
        }

        if task == "binary":

            parameters.update({
                "objective": "binary:logistic",
                "eval_metric": "logloss",
            })

        else:

            parameters.update({
                "objective": "multi:softprob",
                "eval_metric": "mlogloss",
                "num_class": self.n_classes,
            })

        self.model = XGBClassifier(**parameters)

        self.fitted = False
        self.n_features = None

    def fit(self, X, y):

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)

        if X.ndim != 2 or y.ndim != 1:
            raise ValueError("Invalid training dimensions.")

        if len(X) != len(y) or len(X) == 0:
            raise ValueError("Training alignment failed.")

        if np.isinf(X).any():
            raise ValueError("Infinite training predictors.")

        expected = np.arange(self.n_classes)

        if not np.array_equal(np.unique(y), expected):
            raise ValueError(
                "XGBoost requires consecutive encoded classes."
            )

        sample_weight = None

        if self.use_balanced_weights:
            sample_weight = balanced_sample_weights(y)

        self.model.fit(
            X,
            y,
            sample_weight=sample_weight,
        )

        self.n_features = X.shape[1]
        self.fitted = True

        return self

    def predict_proba(self, X):

        if not self.fitted:
            raise RuntimeError("Model is not fitted.")

        X = np.asarray(X, dtype=np.float32)

        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError("Unexpected predictor dimensions.")

        if np.isinf(X).any():
            raise ValueError("Infinite prediction predictors.")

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