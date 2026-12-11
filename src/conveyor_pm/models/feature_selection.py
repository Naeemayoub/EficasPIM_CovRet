"""
Feature-group construction and training-only screening.
"""

from dataclasses import dataclass
import hashlib

import numpy as np
import pandas as pd


GROUP_ORDER = (
    "measured",
    "instantaneous",
    "temporal",
    "vision",
    "vision_temporal",
    "physics",
)


INSTANTANEOUS_PREFIXES = (
    "motor_feat_",
    "conveyor_feat_",
    "tension_feat_",
    "vibration_feat_",
    "env_feat_",
)


@dataclass
class FeatureSelectionResult:

    experiment: str
    candidate_features: list[str]
    selected_features: list[str]
    registry: pd.DataFrame


def classify_feature(name, physics_predictors):

    if name in physics_predictors:
        return "physics"

    if name.startswith("roll_feat_"):

        if "vision" in name:
            return "vision_temporal"

        return "temporal"

    if name.startswith("vis_feat_"):
        return "vision"

    if name.startswith(INSTANTANEOUS_PREFIXES):
        return "instantaneous"

    if name.endswith("_valid"):
        return "measured"

    raise ValueError(
        f"Unrecognized predictor family: {name}"
    )


def build_feature_groups(
    causal_predictors,
    physics_predictors,
):

    groups = {
        group: []
        for group in GROUP_ORDER
    }

    predictors = (
        list(causal_predictors)
        + list(physics_predictors)
    )

    if len(predictors) != len(set(predictors)):

        raise ValueError(
            "Duplicate predictor names."
        )

    physics_set = set(physics_predictors)

    for name in predictors:

        group = classify_feature(
            name,
            physics_set,
        )

        groups[group].append(name)

    assigned = [
        name
        for features in groups.values()
        for name in features
    ]

    if (
        len(assigned) != len(predictors)
        or set(assigned) != set(predictors)
    ):

        raise ValueError(
            "Feature-group assignment is incomplete."
        )

    return groups


def build_experiment_features(
    groups,
    experiment_config,
):

    selected_groups = experiment_config["groups"]

    unknown = set(selected_groups) - set(groups)

    if unknown:

        raise ValueError(
            f"Unknown feature groups: {unknown}"
        )

    features = [
        name
        for group in selected_groups
        for name in groups[group]
    ]

    if not features:

        raise ValueError(
            "Experiment has no candidate predictors."
        )

    if len(features) != len(set(features)):

        raise ValueError(
            "Duplicate experiment predictors."
        )

    return features


def numeric_values(series):

    values = series.to_numpy(
        dtype=np.float64,
        na_value=np.nan,
        copy=True,
    )

    values[~np.isfinite(values)] = np.nan

    # Normalize signed zeros for duplicate hashing.
    values[values == 0] = 0.0

    # Normalize NaN representations.
    values[np.isnan(values)] = np.nan

    return values


def fingerprint(values):

    contiguous = np.ascontiguousarray(
        values,
        dtype=np.float64,
    )

    return hashlib.sha256(
        contiguous.tobytes()
    ).hexdigest()


def screen_training_features(
    training_frame,
    candidate_features,
    groups,
    config,
    experiment,
):

    partition_column = config["columns"]["partition"]

    if set(
        training_frame[partition_column].unique()
    ) != {"train"}:

        raise ValueError(
            "Feature screening requires training data only."
        )

    settings = config["feature_selection"]

    if settings.get(
        "correlation_filter", {}
    ).get("enabled", False):

        raise NotImplementedError(
            "Correlation filtering is disabled "
            "for the initial benchmark."
        )

    if settings.get(
        "supervised_selection", {}
    ).get("enabled", False):

        raise NotImplementedError(
            "Supervised selection is disabled "
            "for the initial benchmark."
        )

    group_lookup = {
        feature: group
        for group, features in groups.items()
        for feature in features
    }

    selected = []
    registry = []

    seen = {}

    minimum_availability = float(
        settings["minimum_training_availability"]
    )

    for feature in candidate_features:

        if feature not in training_frame.columns:

            raise KeyError(
                f"Missing candidate feature: {feature}"
            )

        values = numeric_values(
            training_frame[feature]
        )

        finite = np.isfinite(values)
        observed = values[finite]

        available_count = int(finite.sum())
        availability = float(finite.mean())

        unique_count = (
            int(np.unique(observed).size)
            if available_count
            else 0
        )

        reason = "selected"
        duplicate_of = None

        if (
            settings["remove_all_missing"]
            and available_count == 0
        ):

            reason = "training_all_missing"

        elif availability < minimum_availability:

            reason = "training_low_availability"

        elif (
            settings["remove_constant"]
            and unique_count <= 1
        ):

            reason = "training_constant"

        elif settings["remove_exact_duplicates"]:

            digest = fingerprint(values)

            for previous in seen.get(digest, []):

                previous_values = numeric_values(
                    training_frame[previous]
                )

                if np.array_equal(
                    values,
                    previous_values,
                    equal_nan=True,
                ):

                    duplicate_of = previous
                    reason = "training_exact_duplicate"
                    break

            if reason == "selected":

                seen.setdefault(
                    digest, []
                ).append(feature)

        retained = reason == "selected"

        if retained:
            selected.append(feature)

        registry.append({
            "experiment": experiment,
            "feature": feature,
            "feature_group": group_lookup[feature],
            "training_rows": len(training_frame),
            "training_available_rows": available_count,
            "training_availability": availability,
            "training_unique_values": unique_count,
            "selected": retained,
            "selection_reason": reason,
            "duplicate_of": duplicate_of,
        })

    if not selected:

        raise ValueError(
            f"No predictors retained for {experiment}."
        )

    return FeatureSelectionResult(
        experiment=experiment,
        candidate_features=list(candidate_features),
        selected_features=selected,
        registry=pd.DataFrame(registry),
    )


def prepare_feature_experiments(dataset):

    config = dataset.config

    groups = build_feature_groups(
        dataset.causal_predictors,
        dataset.physics_predictors,
    )

    training = dataset.partition("train")

    results = {}

    for name, experiment_config in (
        config["experiments"].items()
    ):

        candidates = build_experiment_features(
            groups,
            experiment_config,
        )

        result = screen_training_features(
            training_frame=training,
            candidate_features=candidates,
            groups=groups,
            config=config,
            experiment=name,
        )

        results[name] = result

        print(
            f"{name}: "
            f"{len(candidates)} candidates -> "
            f"{len(result.selected_features)} selected",
            flush=True,
        )

    return groups, results


def feature_availability_by_partition(dataset):

    records = []

    for partition in (
        "train",
        "calibration",
        "evaluation",
    ):

        subset = dataset.partition(partition)

        for feature in dataset.predictors:

            values = numeric_values(
                subset[feature]
            )

            available = int(
                np.isfinite(values).sum()
            )

            records.append({
                "partition": partition,
                "feature": feature,
                "rows": len(subset),
                "available_rows": available,
                "availability": available / len(subset),
            })

    return pd.DataFrame(records)


def summarize_experiments(results):

    records = []

    for name, result in results.items():

        candidates = len(
            result.candidate_features
        )

        selected = len(
            result.selected_features
        )

        records.append({
            "experiment": name,
            "candidate_predictors": candidates,
            "selected_predictors": selected,
            "excluded_predictors": candidates - selected,
            "retention_fraction": selected / candidates,
        })

    return pd.DataFrame(records)
