"""
Physics-informed feature-fusion classifier.

A common interface for data-driven and hybrid
Random Forest and XGBoost configurations.
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from .random_forest_model import RandomForestModel
from .xgboost_model import XGBoostModel


class HybridModel:

    def __init__(
        self,
        config,
        algorithm,
        task,
        experiment,
        selected_features,
        physics_predictors,
    ):

        self.algorithm = algorithm
        self.task = task
        self.experiment = experiment

        self.features = list(selected_features)

        if not self.features:
            raise ValueError("Empty model feature population.")

        if len(self.features) != len(set(self.features)):
            raise ValueError("Duplicate model features.")

        physics_set = set(physics_predictors)

        self.physics_features = [
            name
            for name in self.features
            if name in physics_set
        ]

        self.data_driven_features = [
            name
            for name in self.features
            if name not in physics_set
        ]

        self.is_hybrid = bool(self.physics_features)

        expected_hybrid = (
            "physics"
            in config["experiments"][experiment]["groups"]
        )

        if self.is_hybrid != expected_hybrid:
            raise ValueError(
                "Physical feature configuration mismatch."
            )

        if expected_hybrid:

            if set(self.physics_features) != physics_set:
                raise ValueError(
                    "Hybrid experiment does not retain "
                    "all expected physical predictors."
                )

        if algorithm == "random_forest":

            self.estimator = RandomForestModel(
                config=config,
                task=task,
            )

        elif algorithm == "xgboost":

            self.estimator = XGBoostModel(
                config=config,
                task=task,
            )

        else:

            raise ValueError(
                f"Unknown algorithm: {algorithm}"
            )

        self.threshold = 0.5
        self.fitted = False

    @property
    def model_id(self):

        return (
            f"{self.experiment}__"
            f"{self.algorithm}__"
            f"{self.task}"
        )

    def fit(self, X, y):

        if X.ndim != 2:
            raise ValueError("Invalid input dimensions.")

        if X.shape[1] != len(self.features):
            raise ValueError("Model feature count mismatch.")

        self.estimator.fit(X, y)

        self.fitted = True

        return self

    def predict_proba(self, X):

        if not self.fitted:
            raise RuntimeError("Model is not fitted.")

        probabilities = self.estimator.predict_proba(X)

        if not np.isfinite(probabilities).all():
            raise RuntimeError("Non-finite probabilities.")

        if (
            np.any(probabilities < -1e-7)
            or np.any(probabilities > 1 + 1e-7)
        ):
            raise RuntimeError("Invalid probability range.")

        if not np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-5,
        ):
            raise RuntimeError(
                "Class probabilities do not sum to one."
            )

        return probabilities

    def set_threshold(self, threshold):

        if self.task != "binary":
            raise ValueError(
                "Threshold selection is binary only."
            )

        threshold = float(threshold)

        if not 0 <= threshold <= 1:
            raise ValueError("Invalid threshold.")

        self.threshold = threshold

        return self

    def predict(self, X):

        probabilities = self.predict_proba(X)

        if self.task == "binary":

            return (
                probabilities[:, 1] >= self.threshold
            ).astype(np.int64)

        return np.argmax(
            probabilities, axis=1
        ).astype(np.int64)

    def feature_importance(self):

        importance = np.asarray(
            self.estimator.feature_importances_,
            dtype=float,
        )

        if len(importance) != len(self.features):
            raise RuntimeError(
                "Feature importance alignment failed."
            )

        physics = set(self.physics_features)

        report = pd.DataFrame({
            "model_id": self.model_id,
            "experiment": self.experiment,
            "algorithm": self.algorithm,
            "task": self.task,
            "feature": self.features,
            "importance": importance,
            "physics_feature": [
                name in physics
                for name in self.features
            ],
        })

        return report.sort_values(
            "importance",
            ascending=False,
        ).reset_index(drop=True)

    def metadata(self):

        return {
            "model_id": self.model_id,
            "experiment": self.experiment,
            "algorithm": self.algorithm,
            "task": self.task,
            "is_hybrid": self.is_hybrid,
            "predictor_count": len(self.features),
            "data_driven_predictor_count": len(
                self.data_driven_features
            ),
            "physics_predictor_count": len(
                self.physics_features
            ),
            "features": self.features,
            "physics_features": self.physics_features,
            "threshold": self.threshold,
            "verified_failures": False,
        }

    def save(self, directory):

        if not self.fitted:
            raise RuntimeError(
                "Cannot save an unfitted classifier."
            )

        directory = Path(directory)

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        model_path = directory / "classifier.joblib"

        joblib.dump(
            self,
            model_path,
            compress=3,
        )

        metadata_path = directory / "model_metadata.json"

        metadata_path.write_text(
            json.dumps(
                self.metadata(),
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        if self.algorithm == "xgboost":

            self.estimator.model.save_model(
                str(directory / "xgboost_model.json")
            )

        return model_path

    @classmethod
    def load(cls, path):

        # Load only trusted, locally generated artifacts.
        instance = joblib.load(path)

        if not isinstance(instance, cls):
            raise TypeError("Unexpected serialized model.")

        if not instance.fitted:
            raise RuntimeError(
                "Serialized model is not fitted."
            )

        return instance