
"""
Causal sequence dataset construction for conveyor condition monitoring.

Complete scenario trajectories supply historical observations.
The existing supervised dataset defines prediction endpoints.

No model fitting or preprocessing is performed in this module.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


PARTITIONS = ("train", "calibration", "evaluation")


def require(condition: bool, message: str) -> None:
    if not bool(condition):
        raise ValueError(message)


def load_deep_learning_config(
    root: Path,
    config_path: Path | None = None,
) -> dict[str, Any]:

    root = Path(root)

    path = (
        Path(config_path)
        if config_path is not None
        else root / "configs/deep_learning.yaml"
    )

    with path.open("r", encoding="utf-8") as file:
        document = yaml.safe_load(file)

    require(
        "deep_learning" in document,
        "Missing deep_learning configuration section.",
    )

    return document["deep_learning"]


def load_sequence_feature_groups(
    root: Path,
    config: dict,
) -> dict[str, list[str]]:

    path = root / config["storage"]["predictor_manifest"]

    with path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    causal = manifest["causal_predictors"]
    physics = manifest["physics_predictors"]

    require(
        manifest.get("physics_fit") == "original_train_only",
        "Physics reference fitting provenance is invalid.",
    )

    require(
        manifest.get("verified_failures") is False,
        "Unexpected failure verification status.",
    )

    measured = [
        name for name in causal
        if name.endswith("_valid")
    ]

    vision = [
        name for name in causal
        if name.startswith("vis_feat_")
    ]

    expected = config["expected_dataset"]

    require(
        len(measured) == expected["measured_predictors"],
        f"Unexpected measured predictor count: {len(measured)}",
    )

    require(
        len(physics) == expected["physics_predictors"],
        f"Unexpected physics predictor count: {len(physics)}",
    )

    all_features = measured + physics + vision

    require(
        len(all_features) == len(set(all_features)),
        "Duplicate names in sequential feature groups.",
    )

    require(
        all(name.startswith("scenario_phys_") for name in physics),
        "Unexpected physical residual naming.",
    )

    require(
        len(vision) > 0,
        "No approved instantaneous vision predictors found.",
    )

    return {
        "measured": measured,
        "physics": physics,
        "vision": vision,
    }


def build_input_configurations(
    feature_groups: dict[str, list[str]],
    config: dict,
) -> dict[str, list[str]]:

    configurations = {}

    for name, specification in config[
        "input_configurations"
    ].items():

        features = []

        for group in ("measured", "physics", "vision"):
            if specification.get(group, False):
                features.extend(feature_groups[group])

        require(
            len(features) > 0,
            f"No features selected for {name}.",
        )

        configurations[name] = features

    return configurations


def normalize_metadata(
    frame: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:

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

        require(
            frame[name].notna().all(),
            f"Missing timestamps in {name}.",
        )

    for key in (
        "episode",
        "pair",
        "parent_segment",
        "partition",
        "date",
    ):
        name = columns[key]

        require(
            frame[name].notna().all(),
            f"Missing metadata in {name}.",
        )

        frame[name] = frame[name].astype(str)

    return frame


@dataclass
class SequenceDatasetBundle:

    trajectories: pd.DataFrame
    endpoints: pd.DataFrame
    feature_groups: dict[str, list[str]]
    input_configurations: dict[str, list[str]]
    config: dict

    @property
    def all_features(self) -> list[str]:

        return list(
            dict.fromkeys(
                self.feature_groups["measured"]
                + self.feature_groups["physics"]
                + self.feature_groups["vision"]
            )
        )


def validate_partition_isolation(
    frame: pd.DataFrame,
    config: dict,
) -> None:

    columns = config["columns"]
    partition = columns["partition"]

    require(
        set(frame[partition].unique()) == set(PARTITIONS),
        "Unexpected chronological partition names.",
    )

    for key in (
        "episode",
        "pair",
        "parent_segment",
        "date",
    ):

        group = columns[key]

        counts = frame.groupby(group)[partition].nunique()

        require(
            counts.le(1).all(),
            f"Partition leakage detected through {group}.",
        )

    timestamp = columns["timestamp"]

    for earlier, later in zip(
        PARTITIONS[:-1],
        PARTITIONS[1:],
    ):

        earlier_max = frame.loc[
            frame[partition].eq(earlier),
            timestamp,
        ].max()

        later_min = frame.loc[
            frame[partition].eq(later),
            timestamp,
        ].min()

        require(
            earlier_max < later_min,
            f"Chronological overlap: {earlier} and {later}.",
        )


def load_sequence_dataset(
    root: Path,
    config_path: Path | None = None,
) -> SequenceDatasetBundle:

    root = Path(root)

    config = load_deep_learning_config(
        root,
        config_path,
    )

    columns = config["columns"]
    storage = config["storage"]
    expected = config["expected_dataset"]

    groups = load_sequence_feature_groups(
        root,
        config,
    )

    configurations = build_input_configurations(
        groups,
        config,
    )

    features = list(
        dict.fromkeys(
            groups["measured"]
            + groups["physics"]
            + groups["vision"]
        )
    )

    metadata = list(
        dict.fromkeys(columns.values())
    )

    trajectories = pd.read_parquet(
        root / storage["episode_feature_file"],
        columns=metadata + features,
    )

    endpoints = pd.read_parquet(
        root / storage["supervised_file"],
        columns=metadata,
    )

    trajectories = normalize_metadata(
        trajectories,
        config,
    )

    endpoints = normalize_metadata(
        endpoints,
        config,
    )

    episode = columns["episode"]
    timestamp = columns["timestamp"]
    partition = columns["partition"]
    pair = columns["pair"]
    eligible = columns["eligible"]

    keys = [episode, timestamp]

    require(
        len(endpoints) == expected["supervised_rows"],
        f"Unexpected supervised rows: {len(endpoints)}",
    )

    require(
        trajectories[episode].nunique()
        == expected["episodes"],
        "Unexpected complete episode count.",
    )

    require(
        trajectories[pair].nunique()
        == expected["matched_pairs"],
        "Unexpected matched pair count.",
    )

    require(
        not trajectories.duplicated(keys).any(),
        "Duplicate trajectory timestamps within episodes.",
    )

    require(
        not endpoints.duplicated(keys).any(),
        "Duplicate supervised prediction endpoints.",
    )

    require(
        endpoints[eligible].eq(True).all(),
        "Ineligible observations in supervised dataset.",
    )

    validate_partition_isolation(
        trajectories,
        config,
    )

    validate_partition_isolation(
        endpoints,
        config,
    )

    episode_pairs = (
        trajectories[[pair, episode]]
        .drop_duplicates()
        .groupby(pair)[episode]
        .nunique()
    )

    require(
        episode_pairs.eq(2).all(),
        "Each matched pair must contain two episodes.",
    )

    for name, count in expected[
        "partition_rows"
    ].items():

        actual = int(
            endpoints[partition].eq(name).sum()
        )

        require(
            actual == count,
            f"{name}: expected {count}, received {actual}.",
        )

    interval = pd.Timedelta(
        seconds=config["sequences"][
            "sampling_interval_seconds"
        ]
    )

    for frame in (trajectories, endpoints):

        delay = (
            frame[columns["availability_timestamp"]]
            - frame[timestamp]
        )

        require(
            delay.eq(interval).all(),
            "Unexpected observation availability delay.",
        )

        require(
            frame[timestamp].eq(
                frame[columns["parent_timestamp"]]
            ).all(),
            "Parent timestamp mismatch.",
        )

    # Verify exact agreement with the complete trajectory
    # metadata at every supervised endpoint.

    eligible_trajectories = trajectories.loc[
        trajectories[eligible].eq(True),
        metadata,
    ]

    require(
        len(eligible_trajectories) == len(endpoints),
        "Complete trajectory eligibility count mismatch.",
    )

    matched = endpoints.merge(
        eligible_trajectories,
        on=keys,
        how="outer",
        suffixes=("_supervised", "_trajectory"),
        indicator=True,
        validate="one_to_one",
    )

    require(
        matched["_merge"].eq("both").all(),
        "Supervised endpoint alignment failed.",
    )

    for name in metadata:

        if name in keys:
            continue

        left = matched[f"{name}_supervised"]
        right = matched[f"{name}_trajectory"]

        equal = (
            left.eq(right).fillna(False)
            | (left.isna() & right.isna())
        )

        require(
            equal.all(),
            f"Endpoint metadata mismatch: {name}",
        )

    # Encode the original seven-class label space.

    label_mapping = {
        int(key): int(value)
        for key, value in config["labels"][
            "original_to_encoded"
        ].items()
    }

    encoded = endpoints[
        columns["multiclass_target"]
    ].map(label_mapping)

    require(
        encoded.notna().all(),
        "Unknown supervised multiclass target.",
    )

    endpoints["model_class_id"] = encoded.astype(
        np.int64
    )

    binary = endpoints[columns["binary_target"]]

    require(
        binary.isin([0, 1]).all(),
        "Invalid binary target values.",
    )

    require(
        binary.eq(
            endpoints["model_class_id"].ne(0).astype(int)
        ).all(),
        "Binary and multiclass labels are inconsistent.",
    )

    for name in PARTITIONS:

        subset = endpoints.loc[
            endpoints[partition].eq(name)
        ]

        require(
            set(subset["model_class_id"].unique())
            == set(range(7)),
            f"Missing target classes in {name}.",
        )

    # Verify matched reference-anomaly endpoints.

    matched_targets = endpoints.groupby(
        [pair, columns["parent_timestamp"]]
    )[columns["binary_target"]].agg(
        ["size", "sum"]
    )

    require(
        matched_targets["size"].eq(2).all()
        and matched_targets["sum"].eq(1).all(),
        "Matched reference-anomaly endpoint integrity failed.",
    )

    # Predictors must be numeric.
    # Missing values are deliberately retained.

    for name in features:

        require(
            pd.api.types.is_numeric_dtype(
                trajectories[name]
            )
            or pd.api.types.is_bool_dtype(
                trajectories[name]
            ),
            f"Non-numeric sequence predictor: {name}",
        )

    trajectories = trajectories.sort_values(
        [episode, timestamp]
    ).reset_index(drop=True)

    endpoints = endpoints.sort_values(
        [partition, episode, timestamp]
    ).reset_index(drop=True)

    return SequenceDatasetBundle(
        trajectories=trajectories,
        endpoints=endpoints,
        feature_groups=groups,
        input_configurations=configurations,
        config=config,
    )


def build_sequence_index(
    bundle: SequenceDatasetBundle,
    sequence_length: int,
) -> pd.DataFrame:
    """
    Create endpoint indices without materializing windows.

    Positions refer to the sorted trajectory DataFrame.
    A valid window must remain within one episode and one
    continuous acquisition interval.
    """

    require(
        sequence_length >= 1,
        "Sequence length must be positive.",
    )

    config = bundle.config
    columns = config["columns"]

    episode = columns["episode"]
    timestamp = columns["timestamp"]

    trajectories = bundle.trajectories

    interval = pd.Timedelta(
        seconds=config["sequences"][
            "sampling_interval_seconds"
        ]
    )

    # Start a new contiguous run whenever an episode
    # changes or the expected sampling interval is broken.

    episode_change = trajectories[episode].ne(
        trajectories[episode].shift()
    )

    timestamp_gap = trajectories[timestamp].diff().ne(
        interval
    )

    run_id = (
        episode_change | timestamp_gap
    ).cumsum()

    history = (
        trajectories.groupby(run_id, sort=False)
        .cumcount()
        .add(1)
    )

    positions = trajectories[
        [episode, timestamp]
    ].copy()

    positions["end_position"] = np.arange(
        len(trajectories),
        dtype=np.int64,
    )

    positions["available_history"] = history.to_numpy(
        dtype=np.int64
    )

    index = bundle.endpoints.merge(
        positions,
        on=[episode, timestamp],
        how="left",
        validate="one_to_one",
    )

    require(
        index["end_position"].notna().all(),
        "Missing trajectory positions for endpoints.",
    )

    index["end_position"] = index[
        "end_position"
    ].astype(np.int64)

    index["start_position"] = (
        index["end_position"]
        - sequence_length
        + 1
    )

    index["sequence_length"] = sequence_length

    index["sequence_eligible"] = (
        index["available_history"].ge(sequence_length)
        & index["start_position"].ge(0)
    )

    return index


def summarize_sequence_index(
    index: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:

    partition = config["columns"]["partition"]

    summary = (
        index.groupby(
            [partition, "sequence_length"],
            sort=False,
        )
        .agg(
            requested_endpoints=(
                "sequence_eligible",
                "size",
            ),
            valid_endpoints=(
                "sequence_eligible",
                "sum",
            ),
            minimum_history=(
                "available_history",
                "min",
            ),
            median_history=(
                "available_history",
                "median",
            ),
            maximum_history=(
                "available_history",
                "max",
            ),
        )
        .reset_index()
    )

    summary["excluded_endpoints"] = (
        summary["requested_endpoints"]
        - summary["valid_endpoints"]
    )

    summary["retention"] = (
        summary["valid_endpoints"]
        / summary["requested_endpoints"]
    )

    return summary


def extract_sequence(
    values: np.ndarray,
    start_position: int,
    end_position: int,
) -> np.ndarray:
    """
    Extract one historical sequence.

    This operation does not allocate all overlapping windows.
    The input array must follow the bundle trajectory order.
    """

    require(
        0 <= start_position <= end_position < len(values),
        "Invalid sequence boundaries.",
    )

    return values[
        start_position:end_position + 1
    ]