
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


PARTITION_COLUMN = "reference_partition"

PARTITIONS = (
    "train",
    "calibration",
    "evaluation",
)


@dataclass(frozen=True)
class ReferenceSplitResult:

    assignments: pd.DataFrame

    summary: pd.DataFrame

    daily_summary: pd.DataFrame

    segment_summary: pd.DataFrame

    integrity: dict


def validate_split_fractions(
    train_fraction: float,
    calibration_fraction: float,
    evaluation_fraction: float,
) -> None:

    fractions = np.asarray(
        [
            train_fraction,
            calibration_fraction,
            evaluation_fraction,
        ],
        dtype=float,
    )

    if not np.isfinite(fractions).all():
        raise ValueError(
            "Nonfinite split fractions."
        )

    if np.any(fractions <= 0):
        raise ValueError(
            "All split fractions must be positive."
        )

    if not np.isclose(
        fractions.sum(),
        1.0,
        rtol=0.0,
        atol=1e-10,
    ):
        raise ValueError(
            "Split fractions must sum to one."
        )


def validate_reference_partitions(
    assignments: pd.DataFrame,
    timestamp_column: str = "timestamp",
    segment_column: str = "segment_id",
    date_column: str = "acquisition_date",
    partition_column: str = PARTITION_COLUMN,
) -> dict:

    required = [
        timestamp_column,
        segment_column,
        date_column,
        partition_column,
    ]

    missing = [
        column for column in required
        if column not in assignments.columns
    ]

    if missing:
        raise KeyError(
            f"Missing split columns: {missing}"
        )

    if assignments.empty:
        raise ValueError(
            "Empty reference partition table."
        )

    if assignments[required].isna().any().any():
        raise ValueError(
            "Missing reference partition identifiers."
        )

    if not assignments.index.is_unique:
        raise ValueError(
            "Reference assignment index is not unique."
        )

    timestamps = pd.to_datetime(
        assignments[timestamp_column],
        utc=True,
        errors="raise",
    )

    if timestamps.isna().any():
        raise ValueError(
            "Missing timestamps."
        )

    if assignments.duplicated(
        [segment_column, timestamp_column]
    ).any():

        raise ValueError(
            "Duplicate temporal keys."
        )

    labels = set(
        assignments[partition_column].unique()
    )

    if labels != set(PARTITIONS):

        raise ValueError(
            f"Invalid partition labels: {labels}"
        )

    dates_per_partition = (
        assignments.groupby(
            date_column,
            observed=True,
        )[partition_column]
        .nunique()
    )

    shared_dates = int(
        (dates_per_partition > 1).sum()
    )

    if shared_dates:

        raise ValueError(
            f"Shared acquisition dates: {shared_dates}"
        )

    segments_per_partition = (
        assignments.groupby(
            segment_column,
            observed=True,
        )[partition_column]
        .nunique()
    )

    shared_segments = int(
        (segments_per_partition > 1).sum()
    )

    if shared_segments:

        raise ValueError(
            f"Shared acquisition segments: "
            f"{shared_segments}"
        )

    intervals = {}

    for partition in PARTITIONS:

        mask = assignments[
            partition_column
        ].eq(partition)

        selected = timestamps[mask]

        intervals[partition] = (
            selected.min(),
            selected.max(),
        )

    if not (
        intervals["train"][1]
        < intervals["calibration"][0]
        and intervals["calibration"][1]
        < intervals["evaluation"][0]
    ):

        raise ValueError(
            "Chronological partition overlap."
        )

    return {
        "rows": int(len(assignments)),

        "partitions": list(PARTITIONS),

        "shared_acquisition_dates": 0,

        "shared_acquisition_segments": 0,

        "duplicate_temporal_keys": 0,

        "chronological_order_valid": True,

        "all_rows_assigned": True,

        "integrity_passed": True,

        "evaluation_status": (
            "retrospective_chronological"
        ),
    }


def create_reference_split(
    df: pd.DataFrame,
    train_fraction: float = 0.60,
    calibration_fraction: float = 0.20,
    evaluation_fraction: float = 0.20,
    timestamp_column: str = "timestamp",
    segment_column: str = "segment_id",
    date_column: str = "acquisition_date",
    minimum_train_dates: int = 5,
    minimum_calibration_dates: int = 2,
    minimum_evaluation_dates: int = 2,
) -> ReferenceSplitResult:

    validate_split_fractions(
        train_fraction,
        calibration_fraction,
        evaluation_fraction,
    )

    required = [
        timestamp_column,
        segment_column,
        date_column,
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise KeyError(
            f"Missing temporal columns: {missing}"
        )

    if df.empty:
        raise ValueError(
            "Cannot split empty dataset."
        )

    if not df.index.is_unique:
        raise ValueError(
            "Input index must be unique."
        )

    if PARTITION_COLUMN in df.columns:
        raise ValueError(
            "Input already contains a reference split."
        )

    if df[required].isna().any().any():
        raise ValueError(
            "Missing temporal identifiers."
        )

    minimum_dates = [
        minimum_train_dates,
        minimum_calibration_dates,
        minimum_evaluation_dates,
    ]

    if any(value < 1 for value in minimum_dates):
        raise ValueError(
            "Minimum partition dates must be positive."
        )

    assignments = df[
        required
    ].copy()

    assignments[timestamp_column] = (
        pd.to_datetime(
            assignments[timestamp_column],
            utc=True,
            errors="raise",
        )
    )

    parsed_dates = pd.to_datetime(
        assignments[date_column],
        utc=True,
        errors="raise",
    )

    if parsed_dates.isna().any():
        raise ValueError(
            "Missing acquisition dates."
        )

    normalized_dates = (
        parsed_dates.dt.normalize()
    )

    actual_utc_dates = (
        assignments[timestamp_column]
        .dt.normalize()
    )

    if not normalized_dates.equals(
        actual_utc_dates
    ):

        raise ValueError(
            "Acquisition date differs from "
            "UTC timestamp date."
        )

    assignments[date_column] = (
        normalized_dates.dt.strftime(
            "%Y-%m-%d"
        )
    )

    dates = sorted(
        assignments[date_column].unique()
    )

    n_dates = len(dates)

    # Floor the training and calibration counts.
    # Remaining dates belong to evaluation.
    n_train = int(
        np.floor(
            n_dates * train_fraction
        )
    )

    n_calibration = int(
        np.floor(
            n_dates * calibration_fraction
        )
    )

    n_evaluation = (
        n_dates
        - n_train
        - n_calibration
    )

    counts = [
        n_train,
        n_calibration,
        n_evaluation,
    ]

    if any(
        actual < minimum
        for actual, minimum
        in zip(counts, minimum_dates)
    ):

        raise ValueError(
            "Insufficient acquisition dates "
            f"for requested split: {counts}"
        )

    train_dates = dates[:n_train]

    calibration_dates = dates[
        n_train:
        n_train + n_calibration
    ]

    evaluation_dates = dates[
        n_train + n_calibration:
    ]

    date_mapping = {
        date: "train"
        for date in train_dates
    }

    date_mapping.update({
        date: "calibration"
        for date in calibration_dates
    })

    date_mapping.update({
        date: "evaluation"
        for date in evaluation_dates
    })

    assignments[PARTITION_COLUMN] = (
        assignments[date_column]
        .map(date_mapping)
    )

    integrity = validate_reference_partitions(
        assignments,
        timestamp_column=timestamp_column,
        segment_column=segment_column,
        date_column=date_column,
    )

    if len(assignments) != len(df):
        raise RuntimeError(
            "Reference split row conservation failed."
        )

    if not assignments.index.equals(df.index):
        raise RuntimeError(
            "Reference split index changed."
        )

    summary_records = []

    for partition in PARTITIONS:

        subset = assignments.loc[
            assignments[
                PARTITION_COLUMN
            ].eq(partition)
        ]

        summary_records.append({
            "partition": partition,

            "rows": int(len(subset)),

            "row_fraction": float(
                len(subset) / len(df)
            ),

            "acquisition_dates": int(
                subset[date_column].nunique()
            ),

            "date_fraction": float(
                subset[date_column].nunique()
                / n_dates
            ),

            "segments": int(
                subset[segment_column].nunique()
            ),

            "first_date": str(
                subset[date_column].min()
            ),

            "last_date": str(
                subset[date_column].max()
            ),

            "first_timestamp": (
                subset[timestamp_column]
                .min()
                .isoformat()
            ),

            "last_timestamp": (
                subset[timestamp_column]
                .max()
                .isoformat()
            ),
        })

    summary = pd.DataFrame(
        summary_records
    )

    daily_summary = (
        assignments.groupby(
            [
                PARTITION_COLUMN,
                date_column,
            ],
            observed=True,
            sort=False,
        )
        .agg(
            rows=(timestamp_column, "size"),

            segments=(
                segment_column,
                "nunique",
            ),

            first_timestamp=(
                timestamp_column,
                "min",
            ),

            last_timestamp=(
                timestamp_column,
                "max",
            ),
        )
        .reset_index()
        .sort_values(date_column)
    )

    segment_summary = (
        assignments.groupby(
            [
                PARTITION_COLUMN,
                segment_column,
            ],
            observed=True,
            sort=False,
        )
        .agg(
            rows=(timestamp_column, "size"),

            first_timestamp=(
                timestamp_column,
                "min",
            ),

            last_timestamp=(
                timestamp_column,
                "max",
            ),
        )
        .reset_index()
        .sort_values("first_timestamp")
    )

    integrity["row_conservation"] = True

    integrity["index_preserved"] = True

    return ReferenceSplitResult(
        assignments=assignments,

        summary=summary,

        daily_summary=daily_summary,

        segment_summary=segment_summary,

        integrity=integrity,
    )


def attach_reference_partitions(
    df: pd.DataFrame,
    assignments: pd.DataFrame,
    timestamp_column: str = "timestamp",
    segment_column: str = "segment_id",
) -> pd.DataFrame:

    keys = [
        segment_column,
        timestamp_column,
    ]

    if PARTITION_COLUMN in df.columns:
        raise ValueError(
            "Reference partition already attached."
        )

    if not df.index.is_unique:
        raise ValueError(
            "Input index must be unique."
        )

    if df.duplicated(keys).any():
        raise ValueError(
            "Duplicate input temporal keys."
        )

    if assignments.duplicated(keys).any():
        raise ValueError(
            "Duplicate assignment temporal keys."
        )

    if len(assignments) != len(df):
        raise ValueError(
            "Assignment row count differs."
        )

    lookup = assignments[
        keys + [PARTITION_COLUMN]
    ].copy()

    lookup[timestamp_column] = (
        pd.to_datetime(
            lookup[timestamp_column],
            utc=True,
            errors="raise",
        )
    )

    input_keys = df[keys].copy()

    input_keys[timestamp_column] = (
        pd.to_datetime(
            input_keys[timestamp_column],
            utc=True,
            errors="raise",
        )
    )

    matched = input_keys.merge(
        lookup,
        on=keys,
        how="left",
        validate="one_to_one",
        sort=False,
    )

    if matched[PARTITION_COLUMN].isna().any():

        raise ValueError(
            "Unmatched reference partition rows."
        )

    result = df.copy()

    result[PARTITION_COLUMN] = (
        matched[PARTITION_COLUMN].to_numpy()
    )

    if len(result) != len(df):
        raise RuntimeError(
            "Partition attachment changed row count."
        )

    pd.testing.assert_frame_equal(
        df,
        result.loc[:, df.columns],
        check_exact=True,
    )

    return result


def require_training_partition(
    df: pd.DataFrame,
    partition_column: str = PARTITION_COLUMN,
) -> None:

    if partition_column not in df.columns:

        raise KeyError(
            f"Missing partition column: "
            f"{partition_column}"
        )

    if df.empty:
        raise ValueError(
            "Empty training dataset."
        )

    if not df[partition_column].eq(
        "train"
    ).fillna(False).all():

        raise ValueError(
            "Reference fitting requires exclusively "
            "training partition observations."
        )