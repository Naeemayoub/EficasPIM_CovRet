
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pandas.api.types import (
    is_bool_dtype,
    is_numeric_dtype,
)


MEASURED_SENSOR_COLUMNS = (
    "motor_speed_rpm_valid",
    "encoder_rpm_valid",
    "motor_voltage_v_valid",
    "motor_current_a_valid",
    "motor_frequency_hz_valid",
    "belt_tension_n_valid",
    "vibration_fatigue_m_s_valid",
    "vibration_impact_m_s2_valid",
    "temperature_internal_c_valid",
    "temperature_external_c_valid",
    "temperature_vibration_sensor_c_valid",
)


ANALYTICAL_PREFIXES = (
    "motor_feat_",
    "conveyor_feat_",
    "tension_feat_",
    "vibration_feat_",
    "env_feat_",
    "act_feat_",
    "vis_feat_",
    "roll_feat_",
)


QUALITY_PREFIXES = (
    "roll_q_",
    "quality_",
    "qual_feat_",
    "qual_q_",
    "q_feat_",
)


METADATA_COLUMNS = {
    "timestamp",
    "data_available_timestamp",
    "aligned_timestamp",
    "bin_end_timestamp",
    "segment_id",
    "acquisition_date",
    "source_file",
    "source_row",
    "grid_index",
    "grid_elapsed_s",
    "preprocessing_mode",
}


QUALITY_MARKERS = (
    "input_available",
    "input_coverage",
    "input_imputed",
    "uses_offline_reconstruction",
    "availability",
    "available_flag",
    "imputed_flag",
    "channel_present",
    "inconsistency_flag",
    "censored_flag",
    "reference_available",
    "reference_ambiguous",
    "count_valid_flag",
    "distance_valid_flag",
    "class_counts_valid_flag",
    "coverage_fraction",
)


HUMIDITY_MARKERS = (
    "humidity",
    "dew_point",
    "psychrometric",
)


REDUNDANT_FEATURES = {
    "vis_feat_visual_loading_proxy",
    "vibration_feat_fatigue_mm_s",
    "act_feat_belt_tension_n",
}


UNCALIBRATED_FEATURES = {
    "conveyor_feat_expected_encoder_rpm",
    "conveyor_feat_encoder_residual_rpm",
    "conveyor_feat_relative_speed_deficit",
    "conveyor_feat_linear_speed_m_s",
    "tension_feat_normalized",
    "tension_feat_deviation_n",
    "tension_feat_relative_deviation",
    "act_feat_relative_position_mm",
}


def validate_integrated_input(
    df: pd.DataFrame,
    timestamp_column: str = "timestamp",
    segment_column: str = "segment_id",
    availability_timestamp_column: str = (
        "data_available_timestamp"
    ),
    sampling_interval_seconds: float = 1.0,
) -> dict[str, Any]:

    if df.empty:
        raise ValueError("Input dataset is empty.")

    if not df.columns.is_unique:
        raise ValueError("Duplicate input column names.")

    if not df.index.is_unique:
        raise ValueError("Input index must be unique.")

    if (
        not np.isfinite(sampling_interval_seconds)
        or sampling_interval_seconds <= 0
    ):
        raise ValueError("Invalid sampling interval.")

    required = [
        timestamp_column,
        segment_column,
        availability_timestamp_column,
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise KeyError(
            f"Missing temporal columns: {missing}"
        )

    timestamps = pd.to_datetime(
        df[timestamp_column],
        utc=True,
        errors="raise",
    )

    available = pd.to_datetime(
        df[availability_timestamp_column],
        utc=True,
        errors="raise",
    )

    if (
        timestamps.isna().any()
        or available.isna().any()
        or df[segment_column].isna().any()
    ):
        raise ValueError("Missing temporal identifiers.")

    temporal = pd.DataFrame({
        "segment": df[segment_column],
        "timestamp": timestamps,
    })

    duplicate_keys = int(
        temporal.duplicated(
            ["segment", "timestamp"]
        ).sum()
    )

    if duplicate_keys:
        raise ValueError(
            f"Duplicate temporal keys: {duplicate_keys}"
        )

    temporal = temporal.sort_values(
        ["segment", "timestamp"],
        kind="stable",
    )

    differences = (
        temporal.groupby(
            "segment",
            sort=False,
            observed=True,
        )["timestamp"]
        .diff()
        .dt.total_seconds()
        .dropna()
    )

    irregular_intervals = int(
        (
            ~np.isclose(
                differences.to_numpy(),
                sampling_interval_seconds,
                rtol=0.0,
                atol=1e-6,
            )
        ).sum()
    )

    if irregular_intervals:
        raise ValueError(
            "Irregular sampling intervals detected: "
            f"{irregular_intervals}"
        )

    expected_available = (
        timestamps
        + pd.to_timedelta(
            sampling_interval_seconds,
            unit="s",
        )
    )

    invalid_availability = int(
        available.ne(expected_available).sum()
    )

    if invalid_availability:
        raise ValueError(
            "Invalid bin availability timestamps: "
            f"{invalid_availability}"
        )

    return {
        "input_rows": int(len(df)),
        "input_columns": int(len(df.columns)),
        "segments": int(
            df[segment_column].nunique()
        ),
        "duplicate_temporal_keys": duplicate_keys,
        "irregular_intervals": irregular_intervals,
        "invalid_availability_timestamps": (
            invalid_availability
        ),
        "sampling_interval_seconds": float(
            sampling_interval_seconds
        ),
        "input_valid": True,
    }


def count_infinite_values(
    series: pd.Series,
) -> int:

    if not is_numeric_dtype(series.dtype):
        return 0

    values = series.to_numpy(
        dtype=np.float64,
        na_value=np.nan,
    )

    return int(np.isinf(values).sum())


def validate_integrated_output(
    original: pd.DataFrame,
    featured: pd.DataFrame,
    segment_column: str = "segment_id",
    mode: str = "causal",
) -> dict[str, Any]:

    if mode not in {"causal", "offline"}:
        raise ValueError(f"Invalid mode: {mode}")

    if len(original) != len(featured):
        raise ValueError("Row conservation failed.")

    if not original.index.equals(featured.index):
        raise ValueError("Row index changed.")

    if not featured.columns.is_unique:
        raise ValueError("Duplicate output columns.")

    missing = original.columns.difference(
        featured.columns
    )

    if len(missing):
        raise ValueError(
            f"Original columns removed: {list(missing)}"
        )

    pd.testing.assert_frame_equal(
        original,
        featured.loc[:, original.columns],
        check_exact=True,
        check_dtype=True,
    )

    if not original[segment_column].equals(
        featured[segment_column]
    ):
        raise ValueError("Segment conservation failed.")

    generated = [
        column for column in featured.columns
        if column not in original.columns
    ]

    infinite_counts = {}

    for column in generated:

        count = count_infinite_values(
            featured[column]
        )

        if count:
            infinite_counts[column] = count

    if infinite_counts:
        raise ValueError(
            "Infinite generated features: "
            f"{infinite_counts}"
        )

    reconstruction_violations = {}

    if mode == "causal":

        for column in generated:

            if (
                "uses_offline_reconstruction" in column
                or column.endswith(
                    "_offline_reconstruction_flag"
                )
            ):

                count = int(
                    featured[column]
                    .fillna(False)
                    .astype(bool)
                    .sum()
                )

                if count:
                    reconstruction_violations[
                        column
                    ] = count

    if reconstruction_violations:
        raise ValueError(
            "Causal reconstruction violation: "
            f"{reconstruction_violations}"
        )

    return {
        "input_rows": int(len(original)),
        "output_rows": int(len(featured)),
        "input_columns": int(len(original.columns)),
        "output_columns": int(len(featured.columns)),
        "generated_columns": int(len(generated)),
        "row_conservation": True,
        "segment_conservation": True,
        "original_values_preserved": True,
        "original_dtypes_preserved": True,
        "duplicate_columns": 0,
        "infinite_generated_values": 0,
        "causal_reconstruction_violations": 0,
        "mode": mode,
        "integrity_passed": True,
    }


def identify_feature_role(
    column: str,
    original_columns: set[str],
    module: str,
    mode: str,
) -> str:

    if column in METADATA_COLUMNS:
        return "metadata"

    if column in MEASURED_SENSOR_COLUMNS:
        return "measured_sensor"

    if column in original_columns:
        return "archival_input"

    if module == "quality":
        return "quality_indicator"

    if column.startswith(QUALITY_PREFIXES):
        return "quality_indicator"

    if (
        column.endswith("_mode")
        or column.endswith("_regime")
    ):
        return "metadata"

    if any(
        marker in column
        for marker in QUALITY_MARKERS
    ):
        return "quality_indicator"

    if column.startswith(ANALYTICAL_PREFIXES):

        if mode == "offline":
            return "offline_feature"

        return "analytical_feature"

    return "unclassified"


def build_feature_registry(
    df: pd.DataFrame,
    original_columns: list[str],
    module_columns: dict[str, list[str]],
    mode: str = "causal",
    policy: dict | None = None,
) -> pd.DataFrame:

    if mode not in {"causal", "offline"}:
        raise ValueError(f"Invalid mode: {mode}")

    policy = policy or {}

    original_set = set(original_columns)

    module_lookup = {
        column: module
        for module, columns in module_columns.items()
        for column in columns
    }

    records = []

    for column in df.columns:

        series = df[column]

        module = module_lookup.get(
            column,
            "preprocessing",
        )

        role = identify_feature_role(
            column,
            original_set,
            module,
            mode,
        )

        numeric = bool(
            is_numeric_dtype(series.dtype)
            or is_bool_dtype(series.dtype)
        )

        available = int(series.notna().sum())

        # Descriptive only: these statistics must not
        # determine training feature selection.
        unique_values = (
            int(series.nunique(dropna=True))
            if numeric
            else None
        )

        candidate = False
        reason = "not_an_analytical_predictor"

        if role == "measured_sensor":

            candidate = bool(
                policy.get(
                    "include_measured_sensor_candidates",
                    True,
                )
            )

            reason = (
                "measured_sensor_candidate"
                if candidate
                else "measured_sensors_disabled"
            )

        elif role == "analytical_feature":

            candidate = True
            reason = "analytical_candidate"

        elif role == "quality_indicator":

            candidate = bool(
                policy.get(
                    "include_quality_predictors",
                    False,
                )
            )

            reason = (
                "quality_ablation_candidate"
                if candidate
                else "quality_diagnostic_only"
            )

        if candidate and not numeric:

            candidate = False
            reason = "non_numeric"

        if candidate and any(
            marker in column.lower()
            for marker in HUMIDITY_MARKERS
        ):

            candidate = False
            reason = "humidity_or_psychrometric_excluded"

        if candidate and module == "actuator":

            if not policy.get(
                "include_actuator_predictors",
                False,
            ):
                candidate = False
                reason = "actuator_excluded"

        if candidate and (
            module == "vision"
            or "vision" in column.lower()
            or column.startswith("vis_feat_")
        ):

            if not policy.get(
                "include_vision_predictors",
                True,
            ):
                candidate = False
                reason = "vision_excluded"

        if candidate and column in REDUNDANT_FEATURES:

            candidate = False
            reason = "known_redundant_representation"

        if candidate and column in UNCALIBRATED_FEATURES:

            candidate = False
            reason = "requires_calibration"

        if mode == "offline":

            candidate = False
            reason = "offline_dataset_not_primary_input"

        records.append({
            "column": column,
            "module": module,
            "role": role,
            "dtype": str(series.dtype),
            "numeric": numeric,
            "total_rows": int(len(df)),
            "available_rows": available,
            "missing_rows": int(len(df) - available),
            "coverage_pct": (
                100.0 * available / len(df)
                if len(df)
                else 0.0
            ),
            "unique_values_descriptive": unique_values,
            "all_missing_descriptive": available == 0,
            "constant_descriptive": (
                unique_values == 1
                if unique_values is not None
                else False
            ),
            "candidate_predictor": candidate,
            "eligibility_reason": reason,
            "final_training_selection": (
                "pending_training_partition"
                if candidate
                else "excluded_by_policy"
            ),
            "mode": mode,
        })

    return pd.DataFrame.from_records(records)


def generate_feature_statistics(
    df: pd.DataFrame,
    registry: pd.DataFrame,
) -> pd.DataFrame:

    records = []

    selected = registry.loc[
        registry["numeric"]
        & registry["role"].isin([
            "measured_sensor",
            "analytical_feature",
            "offline_feature",
        ]),
        "column",
    ]

    for column in selected:

        values = (
            pd.to_numeric(
                df[column],
                errors="coerce",
            )
            .astype(float)
            .replace(
                [np.inf, -np.inf],
                np.nan,
            )
            .dropna()
        )

        record = {
            "feature": column,
            "available_rows": int(len(values)),
            "missing_rows": int(
                len(df) - len(values)
            ),
        }

        if values.empty:

            record.update({
                key: None
                for key in (
                    "mean",
                    "std",
                    "minimum",
                    "q01",
                    "q25",
                    "median",
                    "q75",
                    "q99",
                    "maximum",
                )
            })

        else:

            quantiles = values.quantile([
                0.01,
                0.25,
                0.50,
                0.75,
                0.99,
            ])

            record.update({
                "mean": float(values.mean()),
                "std": (
                    float(values.std())
                    if len(values) > 1
                    else None
                ),
                "minimum": float(values.min()),
                "q01": float(quantiles.loc[0.01]),
                "q25": float(quantiles.loc[0.25]),
                "median": float(quantiles.loc[0.50]),
                "q75": float(quantiles.loc[0.75]),
                "q99": float(quantiles.loc[0.99]),
                "maximum": float(values.max()),
            })

        records.append(record)

    return pd.DataFrame.from_records(records)


def generate_group_coverage(
    df: pd.DataFrame,
    columns: list[str],
    group_column: str,
) -> pd.DataFrame:

    if group_column not in df.columns:
        raise KeyError(group_column)

    if not columns:
        return pd.DataFrame()

    # Avoid constructing a large N × D boolean matrix.
    available_count = np.zeros(
        len(df),
        dtype=np.int32,
    )

    for column in columns:

        available_count += (
            df[column]
            .notna()
            .to_numpy(dtype=np.int32)
        )

    temporary = pd.DataFrame({
        "group": df[group_column].to_numpy(),
        "available_features": available_count,
    })

    summary = (
        temporary.groupby(
            "group",
            dropna=False,
            observed=True,
        )
        .agg(
            rows=("available_features", "size"),
            mean_available_features=(
                "available_features",
                "mean",
            ),
            minimum_available_features=(
                "available_features",
                "min",
            ),
        )
        .reset_index()
        .rename(
            columns={"group": group_column}
        )
    )

    summary["candidate_feature_count"] = len(columns)

    summary["mean_candidate_coverage_pct"] = (
        100.0
        * summary["mean_available_features"]
        / len(columns)
    )

    return summary