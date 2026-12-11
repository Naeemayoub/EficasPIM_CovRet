
"""
Missingness-aware preprocessing for recurrent conveyor models.

All feature screening and scaling parameters are fitted
exclusively using training trajectories.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .sequence_dataset import require


def numeric_values(
    frame: pd.DataFrame,
    feature: str,
) -> np.ndarray:

    values = frame[feature].to_numpy(
        dtype=np.float64,
        na_value=np.nan,
        copy=True,
    )

    values[~np.isfinite(values)] = np.nan

    # Canonical representation for duplicate detection.
    values[values == 0] = 0.0

    return values


def fingerprint(values: np.ndarray) -> str:

    canonical = values.copy()
    canonical[np.isnan(canonical)] = np.nan

    return hashlib.sha256(
        canonical.tobytes()
    ).hexdigest()


class SequencePreprocessor:

    def __init__(
        self,
        features: list[str],
        config: dict,
    ):

        self.candidate_features = list(features)
        self.config = dict(config)

        require(
            len(self.candidate_features) > 0,
            "No candidate features supplied.",
        )

        require(
            len(set(self.candidate_features))
            == len(self.candidate_features),
            "Duplicate candidate feature names.",
        )

        self.selected_features = []
        self.means = {}
        self.scales = {}
        self.registry = []

        self.training_rows = 0
        self.fitted = False

    @property
    def output_features(self) -> list[str]:

        features = [
            f"scaled__{name}"
            for name in self.selected_features
        ]

        if self.config["append_availability_mask"]:

            features += [
                f"available__{name}"
                for name in self.selected_features
            ]

        return features

    @property
    def input_dimension(self) -> int:

        return len(self.output_features)

    def fit(
        self,
        frame: pd.DataFrame,
        partition_column: str = "reference_partition",
    ) -> "SequencePreprocessor":

        require(
            len(frame) > 0,
            "Empty preprocessing training frame.",
        )

        require(
            partition_column in frame.columns,
            "Missing partition column.",
        )

        require(
            frame[partition_column].eq("train").all(),
            "Preprocessing must use training rows only.",
        )

        require(
            self.config["fit_partition"] == "train",
            "Invalid preprocessing fit partition.",
        )

        self.fitted = False
        self.selected_features = []
        self.means = {}
        self.scales = {}
        self.registry = []
        self.training_rows = len(frame)

        fingerprints = {}

        for feature in self.candidate_features:

            require(
                feature in frame.columns,
                f"Missing predictor: {feature}",
            )

            values = numeric_values(
                frame,
                feature,
            )

            finite = np.isfinite(values)
            observed = values[finite]

            count = len(observed)
            availability = count / len(values)

            selected = True
            reason = "selected"
            duplicate_of = None

            mean = None
            scale = None

            if count == 0:

                selected = False
                reason = "all_missing"

            elif availability < self.config[
                "minimum_training_availability"
            ]:

                selected = False
                reason = "insufficient_availability"

            else:

                mean = float(np.mean(observed))
                scale = float(np.std(observed, ddof=0))

                require(
                    np.isfinite(mean)
                    and np.isfinite(scale),
                    f"Invalid statistics for {feature}.",
                )

                if (
                    self.config["remove_constant_features"]
                    and scale == 0.0
                ):

                    selected = False
                    reason = "constant_training_feature"

                if selected and self.config[
                    "remove_exact_duplicates"
                ]:

                    digest = fingerprint(values)

                    if digest in fingerprints:

                        previous = fingerprints[digest]

                        previous_values = numeric_values(
                            frame,
                            previous,
                        )

                        if np.array_equal(
                            values,
                            previous_values,
                            equal_nan=True,
                        ):

                            selected = False
                            reason = "exact_training_duplicate"
                            duplicate_of = previous

                    if selected:
                        fingerprints[digest] = feature

            if selected:

                self.selected_features.append(feature)
                self.means[feature] = mean

                self.scales[feature] = (
                    scale if scale > 0 else 1.0
                )

            self.registry.append({
                "feature": feature,
                "training_rows": len(values),
                "available_rows": count,
                "training_availability": availability,
                "training_mean": mean,
                "training_std": scale,
                "selected": selected,
                "selection_reason": reason,
                "duplicate_of": duplicate_of,
            })

        require(
            len(self.selected_features) > 0,
            "All sequential predictors were excluded.",
        )

        self.fitted = True

        return self

    def transform(
        self,
        frame: pd.DataFrame,
    ) -> np.ndarray:

        require(
            self.fitted,
            "Sequence preprocessor is not fitted.",
        )

        rows = len(frame)
        channels = len(self.selected_features)

        output = np.zeros(
            (rows, self.input_dimension),
            dtype=np.float32,
        )

        append_masks = self.config[
            "append_availability_mask"
        ]

        for index, feature in enumerate(
            self.selected_features
        ):

            values = numeric_values(
                frame,
                feature,
            )

            finite = np.isfinite(values)

            standardized = (
                values[finite] - self.means[feature]
            ) / self.scales[feature]

            require(
                np.isfinite(standardized).all(),
                f"Non-finite scaled values: {feature}",
            )

            require(
                np.abs(standardized).max(initial=0)
                <= np.finfo(np.float32).max,
                f"Float32 overflow: {feature}",
            )

            output[finite, index] = (
                standardized.astype(np.float32)
            )

            if append_masks:

                output[:, channels + index] = (
                    finite.astype(np.float32)
                )

        require(
            np.isfinite(output).all(),
            "Non-finite sequential input detected.",
        )

        return output

    def registry_frame(self) -> pd.DataFrame:

        return pd.DataFrame(self.registry)

    def save(
        self,
        path: Path,
    ) -> None:

        require(
            self.fitted,
            "Cannot save an unfitted preprocessor.",
        )

        path = Path(path)
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        document = {
            "schema_version": 1,
            "candidate_features": self.candidate_features,
            "selected_features": self.selected_features,
            "output_features": self.output_features,
            "means": self.means,
            "scales": self.scales,
            "registry": self.registry,
            "config": self.config,
            "training_rows": self.training_rows,
            "fit_partition": "train",
        }

        with path.open("w", encoding="utf-8") as file:

            json.dump(
                document,
                file,
                indent=2,
                allow_nan=False,
            )

    @classmethod
    def load(
        cls,
        path: Path,
    ) -> "SequencePreprocessor":

        with Path(path).open(
            "r",
            encoding="utf-8",
        ) as file:

            document = json.load(file)

        require(
            document["schema_version"] == 1,
            "Unsupported preprocessing schema.",
        )

        require(
            document["fit_partition"] == "train",
            "Invalid preprocessing provenance.",
        )

        instance = cls(
            features=document["candidate_features"],
            config=document["config"],
        )

        instance.selected_features = document[
            "selected_features"
        ]

        instance.means = document["means"]
        instance.scales = document["scales"]
        instance.registry = document["registry"]
        instance.training_rows = document["training_rows"]

        require(
            instance.output_features
            == document["output_features"],
            "Serialized feature order mismatch.",
        )

        require(
            set(instance.selected_features)
            == set(instance.means)
            == set(instance.scales),
            "Serialized statistics mismatch.",
        )

        require(
            all(
                np.isfinite(value) and value > 0
                for value in instance.scales.values()
            ),
            "Invalid serialized scaling parameters.",
        )

        instance.fitted = True

        return instance


def fit_sequence_preprocessor(
    bundle,
    configuration: str,
) -> SequencePreprocessor:

    require(
        configuration in bundle.input_configurations,
        f"Unknown configuration: {configuration}",
    )

    partition_column = bundle.config[
        "columns"
    ]["partition"]

    features = bundle.input_configurations[
        configuration
    ]

    training = bundle.trajectories.loc[
        bundle.trajectories[
            partition_column
        ].eq("train"),
        [partition_column] + features,
    ]

    preprocessor = SequencePreprocessor(
        features=features,
        config=bundle.config["preprocessing"],
    )

    preprocessor.fit(
        training,
        partition_column=partition_column,
    )

    if configuration in ("S2", "S3"):

        required_physics = set(
            bundle.feature_groups["physics"]
        )

        missing_physics = (
            required_physics
            - set(preprocessor.selected_features)
        )

        require(
            not missing_physics,
            "Physical residuals excluded during screening: "
            f"{sorted(missing_physics)}",
        )

    return preprocessor