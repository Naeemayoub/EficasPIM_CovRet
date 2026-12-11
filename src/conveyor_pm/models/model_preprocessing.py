"""
Training-only model preprocessing.

Supports:
    Random Forest: training median imputation.
    XGBoost: native missing-value handling.

No scaling or target-dependent transformations.
"""

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd


@dataclass
class PreparedPartition:

    name: str
    X: np.ndarray
    y: np.ndarray
    metadata: pd.DataFrame


class ModelPreprocessor:

    SCHEMA_VERSION = 1

    def __init__(
        self,
        algorithm,
        features,
        missing_strategy,
        dtype="float32",
    ):

        if algorithm not in (
            "random_forest",
            "xgboost",
        ):

            raise ValueError(
                f"Unsupported algorithm: {algorithm}"
            )

        if missing_strategy not in (
            "median",
            "native",
        ):

            raise ValueError(
                f"Unsupported missing strategy: "
                f"{missing_strategy}"
            )

        self.algorithm = algorithm
        self.features = list(features)
        self.missing_strategy = missing_strategy
        self.dtype = np.dtype(dtype)

        if not self.features:

            raise ValueError(
                "No selected features."
            )

        if len(self.features) != len(set(self.features)):

            raise ValueError(
                "Duplicate preprocessing features."
            )

        if self.dtype not in (
            np.dtype("float32"),
            np.dtype("float64"),
        ):

            raise ValueError(
                "Model dtype must be float32 or float64."
            )

        self.medians = None
        self.training_rows = None
        self.fitted = False

    def _numeric_matrix(self, frame):

        missing_columns = [
            name
            for name in self.features
            if name not in frame.columns
        ]

        if missing_columns:

            raise KeyError(
                f"Missing model predictors: "
                f"{missing_columns}"
            )

        matrix = frame[
            self.features
        ].to_numpy(
            dtype=np.float64,
            na_value=np.nan,
            copy=True,
        )

        matrix[~np.isfinite(matrix)] = np.nan

        # Prevent overflow when converting to float32.
        maximum = np.finfo(self.dtype).max

        if np.any(
            np.isfinite(matrix)
            & (np.abs(matrix) > maximum)
        ):

            raise ValueError(
                "Predictor exceeds configured numeric range."
            )

        return matrix

    def fit(
        self,
        frame,
        partition_column="reference_partition",
    ):

        if partition_column not in frame.columns:

            raise KeyError(
                "Training partition metadata is required."
            )

        partitions = set(
            frame[partition_column].unique()
        )

        if partitions != {"train"}:

            raise ValueError(
                "Preprocessing must be fitted on "
                "training observations only."
            )

        if len(frame) == 0:

            raise ValueError(
                "Empty preprocessing training dataset."
            )

        matrix = self._numeric_matrix(frame)

        available = np.isfinite(matrix).sum(axis=0)

        if np.any(available == 0):

            bad = [
                self.features[index]
                for index in np.flatnonzero(
                    available == 0
                )
            ]

            raise ValueError(
                f"All-missing selected predictors: {bad}"
            )

        if self.missing_strategy == "median":

            self.medians = np.nanmedian(
                matrix,
                axis=0,
            )

            if not np.isfinite(self.medians).all():

                raise ValueError(
                    "Non-finite training medians."
                )

        else:

            self.medians = None

        self.training_rows = len(frame)
        self.fitted = True

        return self

    def transform(self, frame):

        if not self.fitted:

            raise RuntimeError(
                "Preprocessor must be fitted first."
            )

        matrix = self._numeric_matrix(frame)

        if self.missing_strategy == "median":

            rows, columns = np.where(
                np.isnan(matrix)
            )

            matrix[rows, columns] = (
                self.medians[columns]
            )

            if not np.isfinite(matrix).all():

                raise ValueError(
                    "Random Forest input remains non-finite."
                )

        matrix = matrix.astype(
            self.dtype,
            copy=False,
        )

        if np.isinf(matrix).any():

            raise ValueError(
                "Infinite values in transformed matrix."
            )

        return np.ascontiguousarray(matrix)

    def fit_transform(
        self,
        frame,
        partition_column="reference_partition",
    ):

        return self.fit(
            frame,
            partition_column=partition_column,
        ).transform(frame)

    def to_dict(self):

        if not self.fitted:

            raise RuntimeError(
                "Cannot serialize unfitted preprocessor."
            )

        return {
            "schema_version": self.SCHEMA_VERSION,
            "algorithm": self.algorithm,
            "features": self.features,
            "missing_strategy": self.missing_strategy,
            "dtype": self.dtype.name,
            "training_rows": self.training_rows,
            "fit_partition": "train",
            "medians": (
                self.medians.tolist()
                if self.medians is not None
                else None
            ),
        }

    def save(self, path):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_text(
            json.dumps(
                self.to_dict(),
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path):

        payload = json.loads(
            Path(path).read_text(
                encoding="utf-8"
            )
        )

        if payload["schema_version"] != cls.SCHEMA_VERSION:

            raise ValueError(
                "Unsupported preprocessing schema."
            )

        if payload["fit_partition"] != "train":

            raise ValueError(
                "Invalid preprocessing fitting partition."
            )

        instance = cls(
            algorithm=payload["algorithm"],
            features=payload["features"],
            missing_strategy=payload["missing_strategy"],
            dtype=payload["dtype"],
        )

        instance.training_rows = int(
            payload["training_rows"]
        )

        if instance.training_rows <= 0:

            raise ValueError(
                "Invalid serialized training row count."
            )

        if payload["medians"] is not None:

            instance.medians = np.asarray(
                payload["medians"],
                dtype=np.float64,
            )

        if instance.missing_strategy == "median":

            if (
                instance.medians is None
                or instance.medians.shape
                != (len(instance.features),)
                or not np.isfinite(
                    instance.medians
                ).all()
            ):

                raise ValueError(
                    "Invalid serialized training medians."
                )

        elif instance.medians is not None:

            raise ValueError(
                "Native preprocessing must not "
                "contain imputation parameters."
            )

        instance.fitted = True

        return instance


def create_preprocessor(
    algorithm,
    selected_features,
    config,
):

    settings = config["preprocessing"]

    algorithm_settings = settings[algorithm]

    if algorithm_settings["scaling"] != "none":

        raise NotImplementedError(
            "Scaling is disabled for tree models."
        )

    if algorithm_settings["add_missing_indicators"]:

        raise NotImplementedError(
            "Missing indicators are disabled "
            "for the initial benchmark."
        )

    return ModelPreprocessor(
        algorithm=algorithm,
        features=selected_features,
        missing_strategy=algorithm_settings[
            "missing_strategy"
        ],
        dtype=settings["numeric_dtype"],
    )


def prepare_partition(
    dataset,
    partition,
    task,
    preprocessor,
):

    frame = dataset.partition(partition)

    X = preprocessor.transform(frame)

    y = dataset.target(
        frame,
        task,
    )

    metadata_columns = list(dict.fromkeys(
        dataset.config["columns"].values()
    ))

    metadata = frame[
        metadata_columns
    ].reset_index(drop=True)

    if not (
        len(X) == len(y) == len(metadata)
    ):

        raise RuntimeError(
            "Prepared partition alignment failed."
        )

    return PreparedPartition(
        name=partition,
        X=X,
        y=y,
        metadata=metadata,
    )


def prepare_experiment(
    dataset,
    selected_features,
    algorithm,
    task,
):

    preprocessor = create_preprocessor(
        algorithm,
        selected_features,
        dataset.config,
    )

    training = dataset.partition("train")

    preprocessor.fit(
        training,
        partition_column=dataset.config[
            "columns"
        ]["partition"],
    )

    prepared = {}

    for partition in (
        "train",
        "calibration",
        "evaluation",
    ):

        prepared[partition] = prepare_partition(
            dataset=dataset,
            partition=partition,
            task=task,
            preprocessor=preprocessor,
        )

    return preprocessor, prepared


def balanced_sample_weights(y):

    y = np.asarray(y)

    if y.ndim != 1 or len(y) == 0:

        raise ValueError(
            "Expected nonempty one-dimensional targets."
        )

    classes, counts = np.unique(
        y,
        return_counts=True,
    )

    weights = {
        int(label): len(y) / (
            len(classes) * count
        )
        for label, count in zip(
            classes,
            counts,
        )
    }

    return np.asarray(
        [weights[int(label)] for label in y],
        dtype=np.float32,
    )