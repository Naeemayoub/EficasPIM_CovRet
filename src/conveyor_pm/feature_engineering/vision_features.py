
"""
Computer vision feature engineering.

PIM_CovRet physics-informed predictive maintenance.

Features are derived from synchronized YOLO observations.

Recorded detections are not unique product counts.
Missing vision observations are not empty observations.
"""

import numpy as np
import pandas as pd

from .feature_utils import (
    require_columns,
    finite_numeric,
    safe_divide,
    backward_derivative,
    validate_temporal_input,
    validate_feature_output,
    calculate_feature_availability
)


VISION_INPUT_COLUMNS = [
    "vision_available",
    "vision_detection_count",
    "vision_WhiteBox_count",
    "vision_GreenBox_count",
    "vision_RedBox_count",
    "vision_other_count",
    "vision_mean_distance_mm",
    "vision_min_distance_mm",
    "vision_max_distance_mm"
]


VISION_FEATURE_COLUMNS = [
    "vis_feat_detection_count",
    "vis_feat_product_presence",
    "vis_feat_multiple_products_flag",
    "vis_feat_whitebox_count",
    "vis_feat_greenbox_count",
    "vis_feat_redbox_count",
    "vis_feat_other_count",
    "vis_feat_whitebox_fraction",
    "vis_feat_greenbox_fraction",
    "vis_feat_redbox_fraction",
    "vis_feat_other_fraction",
    "vis_feat_class_richness",
    "vis_feat_mixed_class_flag",
    "vis_feat_mean_distance_mm",
    "vis_feat_min_distance_mm",
    "vis_feat_max_distance_mm",
    "vis_feat_distance_range_mm",
    "vis_feat_detection_count_rate_s",
    "vis_feat_detection_onset_flag",
    "vis_feat_detection_disappearance_flag",
    "vis_feat_positive_sequence_bins",
    "vis_feat_positive_sequence_elapsed_s",
    "vis_feat_visual_loading_proxy"
]


VISION_QUALITY_COLUMNS = [
    "vis_feat_observation_available_flag",
    "vis_feat_count_valid_flag",
    "vis_feat_class_counts_valid_flag",
    "vis_feat_distance_valid_flag",
    "vis_feat_count_inconsistency_flag",
    "vis_feat_distance_inconsistency_flag",
    "vis_feat_temporal_pair_available_flag",
    "vis_feat_sequence_left_censored_flag",
    "vis_feat_product_reference_ambiguous_flag",
    "vis_feat_uses_offline_reconstruction",
    "vis_feat_availability",
    "vis_feat_mode"
]


CLASS_COLUMNS = {
    "whitebox": "vision_WhiteBox_count",
    "greenbox": "vision_GreenBox_count",
    "redbox": "vision_RedBox_count",
    "other": "vision_other_count"
}


def valid_count(series):

    values = finite_numeric(series)

    valid = (
        values.notna()
        & values.ge(0)
        & values.mod(1).eq(0)
    )

    return values.where(valid)


def nullable_flag(condition, eligible):

    return (
        condition.astype("boolean")
        .mask(~eligible, pd.NA)
    )


def calculate_detection_dynamics(
    df,
    presence,
    detection_count,
    timestamp_column="timestamp",
    segment_column="segment_id",
    sampling_interval_seconds=1.0
):

    timestamps = validate_temporal_input(
        df,
        timestamp_column,
        segment_column
    )

    work = pd.DataFrame({
        "segment": df[segment_column],
        "timestamp": timestamps,
        "presence": presence
    }).sort_values(
        ["segment", "timestamp"],
        kind="stable"
    )

    grouped = work.groupby(
        "segment",
        sort=False,
        observed=True
    )

    previous_presence = grouped[
        "presence"
    ].shift(1)

    dt = grouped[
        "timestamp"
    ].diff().dt.total_seconds()

    consecutive = pd.Series(
        np.isclose(
            dt.to_numpy(),
            sampling_interval_seconds,
            rtol=0,
            atol=1e-6
        ),
        index=work.index
    )

    pair_available = (
        consecutive
        & work["presence"].notna()
        & previous_presence.notna()
    )

    positive = work[
        "presence"
    ].eq(1)

    previous_positive = (
        previous_presence.eq(1)
    )

    onset = nullable_flag(
        positive & previous_presence.eq(0),
        pair_available
    )

    disappearance = nullable_flag(
        work["presence"].eq(0)
        & previous_positive,
        pair_available
    )

    # Positive sequence boundaries:
    # - previous observation not positive
    # - missing observation
    # - timestamp discontinuity
    # - acquisition segment boundary

    sequence_start = (
        positive
        & ~(
            consecutive
            & previous_positive
        )
    )

    sequence_id = sequence_start.cumsum()

    sequence_bins = pd.Series(
        np.nan,
        index=work.index,
        dtype=float
    )

    sequence_bins.loc[
        work["presence"].eq(0)
    ] = 0.0

    positive_bins = (
        work.loc[positive]
        .groupby(
            sequence_id.loc[positive],
            sort=False
        )
        .cumcount()
        .add(1)
    )

    sequence_bins.loc[
        positive_bins.index
    ] = positive_bins.astype(float)

    # Elapsed time between the first and current
    # observed positive bins. First bin = 0 s.

    sequence_elapsed = (
        sequence_bins.sub(1)
        .clip(lower=0)
        * sampling_interval_seconds
    )

    # A sequence is left-censored if its beginning
    # follows missing data or a segment boundary.

    censored_start = (
        sequence_start
        & ~pair_available
    )

    censored_sequence_ids = (
        sequence_id.loc[censored_start]
        .unique()
    )

    censored = nullable_flag(
        positive
        & sequence_id.isin(
            censored_sequence_ids
        ),
        work["presence"].notna()
    )

    count_rate = backward_derivative(
        df,
        detection_count,
        timestamp_column=timestamp_column,
        segment_column=segment_column,
        sampling_interval_seconds=(
            sampling_interval_seconds
        )
    )

    return pd.DataFrame({
        "vis_feat_detection_count_rate_s":
            count_rate,

        "vis_feat_detection_onset_flag":
            onset.reindex(df.index),

        "vis_feat_detection_disappearance_flag":
            disappearance.reindex(df.index),

        "vis_feat_positive_sequence_bins":
            sequence_bins.reindex(df.index),

        "vis_feat_positive_sequence_elapsed_s":
            sequence_elapsed.reindex(df.index),

        "vis_feat_temporal_pair_available_flag":
            pair_available.reindex(df.index),

        "vis_feat_sequence_left_censored_flag":
            censored.reindex(df.index)
    }, index=df.index)


def generate_vision_features(
    df,
    mode="causal",
    timestamp_column="timestamp",
    segment_column="segment_id",
    sampling_interval_seconds=1.0,
    ambiguous_product_classes=("whitebox",),
    distance_tolerance_mm=1e-6
):

    if mode not in ("causal", "offline"):

        raise ValueError(
            f"Unsupported mode: {mode}"
        )

    if (
        not np.isfinite(sampling_interval_seconds)
        or sampling_interval_seconds <= 0
    ):

        raise ValueError(
            "Sampling interval must be positive."
        )

    if (
        not np.isfinite(distance_tolerance_mm)
        or distance_tolerance_mm < 0
    ):

        raise ValueError(
            "Distance tolerance must be nonnegative."
        )

    require_columns(
        df,
        VISION_INPUT_COLUMNS
    )

    validate_temporal_input(
        df,
        timestamp_column,
        segment_column
    )

    new_columns = (
        VISION_FEATURE_COLUMNS
        + VISION_QUALITY_COLUMNS
    )

    collisions = [
        column for column in new_columns
        if column in df.columns
    ]

    if collisions:

        raise ValueError(
            f"Vision features already exist: "
            f"{collisions}"
        )

    ambiguous_classes = {
        str(value).strip().lower()
        for value in ambiguous_product_classes
    }

    unknown_classes = (
        ambiguous_classes
        - set(CLASS_COLUMNS)
    )

    if unknown_classes:

        raise ValueError(
            f"Unknown ambiguous classes: "
            f"{unknown_classes}"
        )

    result = df.copy()

    # --------------------------------------------------
    # 1. Vision observation availability
    # --------------------------------------------------

    available = (
        df["vision_available"]
        .astype("boolean")
        .fillna(False)
        .astype(bool)
    )

    count = valid_count(
        df["vision_detection_count"]
    ).where(available)

    count_valid = (
        available
        & count.notna()
    )

    positive = (
        count_valid
        & count.gt(0)
    )

    empty = (
        count_valid
        & count.eq(0)
    )

    presence = (
        count.gt(0)
        .astype(float)
        .where(count_valid)
    )

    result[
        "vis_feat_detection_count"
    ] = count

    result[
        "vis_feat_product_presence"
    ] = presence

    result[
        "vis_feat_multiple_products_flag"
    ] = nullable_flag(
        count.gt(1),
        count_valid
    )

    # --------------------------------------------------
    # 2. Class composition
    # --------------------------------------------------

    class_counts = pd.DataFrame({
        name: valid_count(df[column])
        for name, column in CLASS_COLUMNS.items()
    }, index=df.index)

    complete_classes = (
        class_counts.notna().all(axis=1)
    )

    class_total = class_counts.sum(
        axis=1,
        min_count=len(CLASS_COLUMNS)
    )

    class_valid = (
        count_valid
        & complete_classes
        & class_total.eq(count)
    )

    count_inconsistency = (
        available
        & (
            ~count_valid
            | ~complete_classes
            | class_total.ne(count)
        )
    )

    class_counts = class_counts.where(
        class_valid,
        axis=0
    )

    for name in CLASS_COLUMNS:

        result[
            f"vis_feat_{name}_count"
        ] = class_counts[name]

        result[
            f"vis_feat_{name}_fraction"
        ] = safe_divide(
            class_counts[name],
            count,
            minimum_absolute_denominator=1.0
        ).where(
            positive & class_valid
        )

    richness = (
        class_counts.gt(0)
        .sum(axis=1)
        .astype(float)
        .where(class_valid)
    )

    result[
        "vis_feat_class_richness"
    ] = richness

    result[
        "vis_feat_mixed_class_flag"
    ] = nullable_flag(
        richness.gt(1),
        class_valid
    )

    # --------------------------------------------------
    # 3. Product distance statistics
    # --------------------------------------------------

    mean_distance = finite_numeric(
        df["vision_mean_distance_mm"]
    )

    min_distance = finite_numeric(
        df["vision_min_distance_mm"]
    )

    max_distance = finite_numeric(
        df["vision_max_distance_mm"]
    )

    distance_values = pd.DataFrame({
        "mean": mean_distance,
        "minimum": min_distance,
        "maximum": max_distance
    })

    complete_distances = (
        distance_values.notna().all(axis=1)
    )

    nonnegative_distances = (
        distance_values.ge(0).all(axis=1)
    )

    ordered_distances = (
        min_distance.le(
            mean_distance
            + distance_tolerance_mm
        )
        & mean_distance.le(
            max_distance
            + distance_tolerance_mm
        )
        & min_distance.le(max_distance)
    )

    # One detection should have identical minimum,
    # mean and maximum distances within tolerance.

    single_detection_consistent = (
        count.ne(1)
        | (
            max_distance - min_distance
        ).abs().le(distance_tolerance_mm)
    )

    distance_valid = (
        positive
        & complete_distances
        & nonnegative_distances
        & ordered_distances
        & single_detection_consistent
    )

    distance_inconsistency = (
        (positive & ~distance_valid)
        | (
            empty
            & distance_values.notna().any(axis=1)
        )
    )

    result[
        "vis_feat_mean_distance_mm"
    ] = mean_distance.where(distance_valid)

    result[
        "vis_feat_min_distance_mm"
    ] = min_distance.where(distance_valid)

    result[
        "vis_feat_max_distance_mm"
    ] = max_distance.where(distance_valid)

    result[
        "vis_feat_distance_range_mm"
    ] = (
        max_distance - min_distance
    ).where(distance_valid)

    # --------------------------------------------------
    # 4. Temporal detection dynamics
    # --------------------------------------------------

    dynamics = calculate_detection_dynamics(
        df,
        presence,
        count,
        timestamp_column=timestamp_column,
        segment_column=segment_column,
        sampling_interval_seconds=(
            sampling_interval_seconds
        )
    )

    for column in dynamics.columns:

        result[column] = dynamics[column]

    # --------------------------------------------------
    # 5. Visual loading proxy
    # --------------------------------------------------

    # Detection count is a contextual proxy.
    # It is not physical mass or unique throughput.

    result[
        "vis_feat_visual_loading_proxy"
    ] = count

    # --------------------------------------------------
    # 6. Product reference ambiguity
    # --------------------------------------------------

    ambiguous = pd.Series(
        False,
        index=df.index
    )

    for name in ambiguous_classes:

        ambiguous |= (
            class_counts[name].gt(0)
        )

    # Unclassified products cannot be reliably
    # associated with the known product references.

    ambiguous |= class_counts["other"].gt(0)

    result[
        "vis_feat_product_reference_ambiguous_flag"
    ] = nullable_flag(
        ambiguous,
        class_valid
    )

    # --------------------------------------------------
    # 7. Quality and provenance
    # --------------------------------------------------

    result[
        "vis_feat_observation_available_flag"
    ] = available

    result[
        "vis_feat_count_valid_flag"
    ] = count_valid

    result[
        "vis_feat_class_counts_valid_flag"
    ] = class_valid

    result[
        "vis_feat_distance_valid_flag"
    ] = distance_valid

    result[
        "vis_feat_count_inconsistency_flag"
    ] = nullable_flag(
        count_inconsistency,
        available
    )

    result[
        "vis_feat_distance_inconsistency_flag"
    ] = nullable_flag(
        distance_inconsistency,
        count_valid
    )

    # Vision observations are never reconstructed
    # in either preprocessing mode.

    result[
        "vis_feat_uses_offline_reconstruction"
    ] = False

    result[
        "vis_feat_availability"
    ] = calculate_feature_availability(
        result,
        VISION_FEATURE_COLUMNS
    )

    result[
        "vis_feat_mode"
    ] = mode

    # --------------------------------------------------
    # 8. Integrity validation
    # --------------------------------------------------

    validate_feature_output(
        original=df,
        featured=result,
        feature_columns=new_columns
    )

    return result


def summarize_vision_features(df):

    require_columns(
        df,
        VISION_FEATURE_COLUMNS
    )

    records = []

    for column in VISION_FEATURE_COLUMNS:

        values = finite_numeric(
            df[column]
        )

        valid = values.dropna()

        records.append({
            "feature": column,
            "total_rows": len(df),
            "available_rows": len(valid),
            "missing_rows": len(df) - len(valid),

            "coverage_pct": (
                100 * len(valid) / len(df)
                if len(df) else np.nan
            ),

            "mean": valid.mean(),
            "std": valid.std(),
            "minimum": valid.min(),
            "q01": valid.quantile(0.01),
            "q25": valid.quantile(0.25),
            "median": valid.quantile(0.50),
            "q75": valid.quantile(0.75),
            "q95": valid.quantile(0.95),
            "q99": valid.quantile(0.99),
            "maximum": valid.max(),
            "unique_values": valid.nunique()
        })

    return pd.DataFrame(records)