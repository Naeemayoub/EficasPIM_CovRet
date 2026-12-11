"""
Supervised dataset loading and integrity validation.

Supervised and physics-informed machine learning.
"""

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd
import yaml


PARTITIONS = ("train", "calibration", "evaluation")


@dataclass
class SupervisedDataset:

    frame: pd.DataFrame
    causal_predictors: list[str]
    physics_predictors: list[str]
    config: dict
    integrity: pd.DataFrame

    @property
    def predictors(self):

        return (
            self.causal_predictors
            + self.physics_predictors
        )

    def partition(self, name):

        if name not in PARTITIONS:
            raise ValueError(
                f"Unknown partition: {name}"
            )

        column = self.config["columns"]["partition"]

        return self.frame.loc[
            self.frame[column].eq(name)
        ].copy()

    def target(self, frame, task):

        columns = self.config["columns"]

        if task == "binary":
            column = columns["binary_target"]

        elif task == "multiclass":
            column = columns[
                "encoded_multiclass_target"
            ]

        else:
            raise ValueError(
                f"Unknown task: {task}"
            )

        return frame[column].to_numpy(
            dtype=np.int64
        )


def load_model_config(path):

    path = Path(path)

    with path.open("r", encoding="utf-8") as file:
        document = yaml.safe_load(file)

    if "supervised_learning" not in document:

        raise ValueError(
            "Missing supervised_learning configuration."
        )

    return document["supervised_learning"]


def load_predictor_manifest(path):

    with Path(path).open(
        "r", encoding="utf-8"
    ) as file:

        manifest = json.load(file)

    causal = manifest["causal_predictors"]
    physics = manifest["physics_predictors"]

    predictors = causal + physics

    if not predictors:
        raise ValueError("Empty predictor manifest.")

    if len(predictors) != len(set(predictors)):

        raise ValueError(
            "Duplicate predictors in manifest."
        )

    if manifest.get("physics_fit") != "original_train_only":

        raise ValueError(
            "Unexpected physical reference fitting policy."
        )

    if manifest.get("verified_failures") is not False:

        raise ValueError(
            "Unexpected failure verification metadata."
        )

    return causal, physics


def validate_predictor_names(predictors, config):

    forbidden = set(config["columns"].values())

    forbidden_prefixes = (
        "scenario_",
        "synthetic_",
        "parent_",
        "phys_",
        "hi_",
        "roll_q_",
        "quality_",
    )

    for feature in predictors:

        if feature in forbidden:

            raise ValueError(
                f"Metadata or target in predictors: {feature}"
            )

        # Only the explicitly regenerated scenario physics
        # features are allowed from the scenario namespace.
        if feature.startswith("scenario_phys_"):
            continue

        if feature.startswith(forbidden_prefixes):

            raise ValueError(
                f"Forbidden predictor: {feature}"
            )

        if feature.endswith(
            ("_imputed_flag", "_value_status")
        ):

            raise ValueError(
                f"Reconstruction metadata in predictors: "
                f"{feature}"
            )


def required_metadata(config):

    columns = config["columns"]

    return list(dict.fromkeys(
        value
        for key, value in columns.items()
        if key != "encoded_multiclass_target"
    ))


def normalize_metadata(frame, config):

    frame = frame.copy()

    columns = config["columns"]

    for key in (
        "timestamp",
        "availability_timestamp",
        "parent_timestamp",
    ):

        name = columns[key]

        frame[name] = pd.to_datetime(
            frame[name],
            utc=True,
            errors="raise",
        )

    date_column = columns["acquisition_date"]

    frame[date_column] = pd.to_datetime(
        frame[date_column],
        errors="raise",
    ).dt.strftime("%Y-%m-%d")

    for key in (
        "partition",
        "segment",
        "parent_segment",
        "pair",
        "episode",
        "class_name",
        "severity",
        "phase",
    ):

        name = columns[key]

        frame[name] = frame[name].astype("string")

    return frame


def encode_targets(frame, config):

    columns = config["columns"]

    original = columns["original_multiclass_target"]
    encoded = columns["encoded_multiclass_target"]
    binary = columns["binary_target"]

    mapping = {
        int(key): int(value)
        for key, value in config["labels"][
            "original_to_encoded"
        ].items()
    }

    if sorted(mapping.values()) != list(
        range(len(mapping))
    ):

        raise ValueError(
            "Encoded classes must be consecutive."
        )

    for name in (original, binary):

        values = pd.to_numeric(
            frame[name],
            errors="raise",
        )

        if (
            values.isna().any()
            or not np.isfinite(values).all()
            or not values.mod(1).eq(0).all()
        ):

            raise ValueError(
                f"Invalid target values: {name}"
            )

        frame[name] = values.astype("int64")

    unknown = set(frame[original].unique()) - set(mapping)

    if unknown:

        raise ValueError(
            f"Unknown original classes: {unknown}"
        )

    frame[encoded] = (
        frame[original]
        .map(mapping)
        .astype("int64")
    )

    if not frame[binary].isin([0, 1]).all():

        raise ValueError(
            "Binary targets must be zero or one."
        )

    expected_binary = frame[encoded].ne(0).astype(int)

    if not frame[binary].eq(expected_binary).all():

        raise ValueError(
            "Binary and multiclass targets disagree."
        )

    return frame


def validate_original_parent_partitions(
    frame,
    original_partitions,
    config,
):

    columns = config["columns"]

    original = original_partitions[
        [
            "segment_id",
            "timestamp",
            "acquisition_date",
            "reference_partition",
        ]
    ].copy()

    original["timestamp"] = pd.to_datetime(
        original["timestamp"],
        utc=True,
        errors="raise",
    )

    original["acquisition_date"] = pd.to_datetime(
        original["acquisition_date"],
        errors="raise",
    ).dt.strftime("%Y-%m-%d")

    original["segment_id"] = (
        original["segment_id"].astype("string")
    )

    original["reference_partition"] = (
        original["reference_partition"].astype("string")
    )

    original = original.rename(
        columns={
            "segment_id": columns["parent_segment"],
            "timestamp": columns["parent_timestamp"],
            "acquisition_date": "_original_date",
            "reference_partition": "_original_partition",
        }
    )

    keys = [
        columns["parent_segment"],
        columns["parent_timestamp"],
    ]

    metadata = frame[
        keys + [
            columns["partition"],
            columns["acquisition_date"],
        ]
    ].drop_duplicates()

    merged = metadata.merge(
        original,
        on=keys,
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    if not merged["_merge"].eq("both").all():

        raise ValueError(
            "Synthetic parent observations not found "
            "in original partition manifest."
        )

    if not merged[columns["partition"]].eq(
        merged["_original_partition"]
    ).all():

        raise ValueError(
            "Synthetic partition differs from parent partition."
        )

    if not merged[columns["acquisition_date"]].eq(
        merged["_original_date"]
    ).all():

        raise ValueError(
            "Synthetic acquisition date differs from parent."
        )


def validate_dataset(frame, config):

    columns = config["columns"]
    expected = config["expected_dataset"]

    partition = columns["partition"]
    date = columns["acquisition_date"]
    pair = columns["pair"]
    episode = columns["episode"]
    parent = columns["parent_segment"]
    parent_time = columns["parent_timestamp"]
    timestamp = columns["timestamp"]
    available = columns["availability_timestamp"]
    binary = columns["binary_target"]
    multiclass = columns["encoded_multiclass_target"]

    checks = []

    def check(name, condition):

        passed = bool(condition)

        checks.append({
            "check": name,
            "passed": passed,
        })

        if not passed:

            raise ValueError(
                f"Dataset integrity check failed: {name}"
            )

    check(
        "expected_total_rows",
        len(frame) == expected["rows"],
    )

    check(
        "required_metadata_available",
        not frame[
            required_metadata(config)
        ].isna().any().any(),
    )

    check(
        "expected_partition_names",
        set(frame[partition].unique()) == set(PARTITIONS),
    )

    check(
        "unique_episode_timestamp",
        not frame.duplicated(
            [episode, timestamp]
        ).any(),
    )

    check(
        "one_second_availability_delay",
        (
            frame[available] - frame[timestamp]
        ).eq(pd.Timedelta(seconds=1)).all(),
    )

    check(
        "parent_timestamp_preserved",
        frame[parent_time].eq(
            frame[timestamp]
        ).all(),
    )

    check(
        "supervised_rows_only",
        frame[
            columns["supervised_eligible"]
        ].eq(True).all(),
    )

    check(
        "expected_pair_count",
        frame[pair].nunique()
        == expected["matched_pairs"],
    )

    for group_column in (
        date,
        parent,
        pair,
        episode,
    ):

        check(
            f"partition_isolation_{group_column}",
            frame.groupby(
                group_column
            )[partition].nunique().le(1).all(),
        )

    check(
        "two_episodes_per_pair",
        frame.groupby(pair)[episode]
        .nunique().eq(2).all(),
    )

    check(
        "single_class_per_labelled_episode",
        frame.groupby(episode)[multiclass]
        .nunique().eq(1).all(),
    )

    check(
        "single_parent_segment_per_pair",
        frame.groupby(pair)[parent]
        .nunique().eq(1).all(),
    )

    check(
        "single_acquisition_date_per_pair",
        frame.groupby(pair)[date]
        .nunique().eq(1).all(),
    )

    matched = frame.groupby(
        [pair, parent_time]
    )[binary].agg(["size", "sum"])

    check(
        "exact_reference_anomaly_matching",
        matched["size"].eq(2).all()
        and matched["sum"].eq(1).all(),
    )

    check(
        "no_parent_observation_reused_across_pairs",
        frame.groupby(
            [parent, parent_time]
        )[pair].nunique().eq(1).all(),
    )

    previous_maximum_date = None

    for name in PARTITIONS:

        subset = frame.loc[
            frame[partition].eq(name)
        ]

        check(
            f"expected_rows_{name}",
            len(subset)
            == expected["partition_rows"][name],
        )

        check(
            f"expected_pairs_{name}",
            subset[pair].nunique()
            == expected["partition_pairs"][name],
        )

        check(
            f"binary_balance_{name}",
            subset[binary].sum() * 2
            == len(subset),
        )

        check(
            f"all_multiclass_targets_{name}",
            set(subset[multiclass].unique())
            == set(range(7)),
        )

        minimum_date = subset[date].min()
        maximum_date = subset[date].max()

        if previous_maximum_date is not None:

            check(
                f"chronological_order_{name}",
                previous_maximum_date < minimum_date,
            )

        previous_maximum_date = maximum_date

    return pd.DataFrame(checks)


def validate_numeric_predictors(frame, predictors):

    for name in predictors:

        if not (
            pd.api.types.is_numeric_dtype(frame[name])
            or pd.api.types.is_bool_dtype(frame[name])
        ):

            raise TypeError(
                f"Non-numeric predictor: {name}"
            )


def load_supervised_dataset(root, config_path=None):

    root = Path(root)

    config_path = (
        root / "configs/models.yaml"
        if config_path is None
        else Path(config_path)
    )

    config = load_model_config(config_path)

    storage = config["storage"]
    expected = config["expected_dataset"]

    causal, physics = load_predictor_manifest(
        root / storage["predictor_manifest"]
    )

    if len(causal) != expected["causal_predictors"]:

        raise ValueError(
            "Unexpected causal predictor count."
        )

    if len(physics) != expected["physics_predictors"]:

        raise ValueError(
            "Unexpected physical predictor count."
        )

    predictors = causal + physics

    validate_predictor_names(
        predictors,
        config,
    )

    metadata = required_metadata(config)

    selected_columns = list(dict.fromkeys(
        metadata + predictors
    ))

    print(
        "Loading supervised dataset...",
        flush=True,
    )

    frame = pd.read_parquet(
        root / storage["dataset_file"],
        columns=selected_columns,
    )

    frame = normalize_metadata(
        frame,
        config,
    )

    frame = encode_targets(
        frame,
        config,
    )

    validate_numeric_predictors(
        frame,
        predictors,
    )

    integrity = validate_dataset(
        frame,
        config,
    )

    original_partitions = pd.read_parquet(
        root / storage["reference_partition_file"],
        columns=[
            "segment_id",
            "timestamp",
            "acquisition_date",
            "reference_partition",
        ],
    )

    validate_original_parent_partitions(
        frame,
        original_partitions,
        config,
    )

    integrity = pd.concat(
        [
            integrity,
            pd.DataFrame([{
                "check": "original_parent_partition_alignment",
                "passed": True,
            }]),
        ],
        ignore_index=True,
    )

    columns = config["columns"]

    frame = frame.sort_values(
        [
            columns["acquisition_date"],
            columns["pair"],
            columns["episode"],
            columns["timestamp"],
        ]
    ).reset_index(drop=True)

    print(
        f"Loaded {len(frame):,} supervised observations.",
        flush=True,
    )

    print(
        f"Integrity checks passed: {len(integrity)}",
        flush=True,
    )

    return SupervisedDataset(
        frame=frame,
        causal_predictors=causal,
        physics_predictors=physics,
        config=config,
        integrity=integrity,
    )