
"""
Vibration peak-indicator feature engineering.

PIM_CovRet predictive maintenance framework.

The available vibration measurements are recorded
peak indicators, not continuous vibration waveforms.

No interpolation, smoothing, clipping or waveform
frequency-domain analysis is performed.
"""

import numpy as np
import pandas as pd

from .feature_utils import (
    require_columns,
    backward_derivative,
    validate_temporal_input,
    validate_feature_output,
    calculate_feature_availability
)


VIBRATION_FEATURE_COLUMNS = [
    "vibration_feat_fatigue_m_s",
    "vibration_feat_fatigue_mm_s",
    "vibration_feat_impact_m_s2",

    "vibration_feat_fatigue_rate_m_s2",
    "vibration_feat_impact_rate_m_s3",

    "vibration_feat_fatigue_absolute_rate_m_s2",
    "vibration_feat_impact_absolute_rate_m_s3",

    "vibration_feat_fatigue_second_derivative_m_s3",
    "vibration_feat_impact_second_derivative_m_s4",

    "vibration_feat_fatigue_log",
    "vibration_feat_impact_log",

    "vibration_feat_fatigue_zero_flag",
    "vibration_feat_impact_zero_flag",

    "vibration_feat_fatigue_raw_negative_flag",
    "vibration_feat_impact_raw_negative_flag"
]


VIBRATION_QUALITY_COLUMNS = [
    "vibration_feat_fatigue_available_flag",
    "vibration_feat_impact_available_flag",
    "vibration_feat_both_available_flag",
    "vibration_feat_input_imputed_flag",
    "vibration_feat_uses_offline_reconstruction",
    "vibration_feat_availability",
    "vibration_feat_mode"
]


def finite_numeric(series):

    return pd.to_numeric(
        series,
        errors="coerce"
    ).astype(float).replace(
        [np.inf, -np.inf],
        np.nan
    )


def nullable_indicator(condition, available):

    result = pd.Series(
        pd.NA,
        index=condition.index,
        dtype="boolean"
    )

    result.loc[available] = (
        condition.loc[available].astype(bool)
    )

    return result


def get_measured_vibration(df, column):

    valid_column = f"{column}_valid"

    require_columns(
        df,
        [column, valid_column]
    )

    values = finite_numeric(
        df[valid_column]
    )

    # Negative vibration magnitudes are invalid.
    # Zero is retained as a valid measurement.

    return values.where(values.ge(0))


def generate_vibration_features(
    df,
    mode="causal",
    fatigue_column="vibration_fatigue_m_s",
    impact_column="vibration_impact_m_s2",
    timestamp_column="timestamp",
    segment_column="segment_id",
    sampling_interval_seconds=1.0,
    fatigue_log_scale_m_s=0.001,
    impact_log_scale_m_s2=1.0
):

    if mode not in ("causal", "offline"):

        raise ValueError(
            f"Unsupported feature mode: {mode}"
        )

    parameters = [
        sampling_interval_seconds,
        fatigue_log_scale_m_s,
        impact_log_scale_m_s2
    ]

    if not all(
        np.isfinite(x) and x > 0
        for x in parameters
    ):

        raise ValueError(
            "Sampling interval and logarithmic "
            "scales must be finite and positive."
        )

    validate_temporal_input(
        df,
        timestamp_column,
        segment_column
    )

    require_columns(
        df,
        [
            fatigue_column,
            impact_column,
            f"{fatigue_column}_valid",
            f"{impact_column}_valid"
        ]
    )

    new_columns = (
        VIBRATION_FEATURE_COLUMNS
        + VIBRATION_QUALITY_COLUMNS
    )

    collisions = [
        c for c in new_columns
        if c in df.columns
    ]

    if collisions:

        raise ValueError(
            f"Vibration features already exist: "
            f"{collisions}"
        )

    result = df.copy()

    # --------------------------------------------------
    # 1. Raw measurements
    # --------------------------------------------------

    raw_fatigue = finite_numeric(
        df[fatigue_column]
    )

    raw_impact = finite_numeric(
        df[impact_column]
    )

    # --------------------------------------------------
    # 2. Valid measured indicators
    # --------------------------------------------------

    # Both modes intentionally use measured values.
    # Offline vibration reconstruction is prohibited.

    fatigue = get_measured_vibration(
        df,
        fatigue_column
    )

    impact = get_measured_vibration(
        df,
        impact_column
    )

    result[
        "vibration_feat_fatigue_m_s"
    ] = fatigue

    result[
        "vibration_feat_fatigue_mm_s"
    ] = 1000.0 * fatigue

    result[
        "vibration_feat_impact_m_s2"
    ] = impact

    # --------------------------------------------------
    # 3. Segment-aware temporal derivatives
    # --------------------------------------------------

    def derivative(values):

        return backward_derivative(
            df,
            values,
            timestamp_column=timestamp_column,
            segment_column=segment_column,
            sampling_interval_seconds=(
                sampling_interval_seconds
            )
        )

    fatigue_rate = derivative(fatigue)

    impact_rate = derivative(impact)

    result[
        "vibration_feat_fatigue_rate_m_s2"
    ] = fatigue_rate

    result[
        "vibration_feat_impact_rate_m_s3"
    ] = impact_rate

    result[
        "vibration_feat_fatigue_absolute_rate_m_s2"
    ] = fatigue_rate.abs()

    result[
        "vibration_feat_impact_absolute_rate_m_s3"
    ] = impact_rate.abs()

    result[
        "vibration_feat_fatigue_second_derivative_m_s3"
    ] = derivative(fatigue_rate)

    result[
        "vibration_feat_impact_second_derivative_m_s4"
    ] = derivative(impact_rate)

    # --------------------------------------------------
    # 4. Dimensionless logarithmic features
    # --------------------------------------------------

    result[
        "vibration_feat_fatigue_log"
    ] = np.log1p(
        fatigue / fatigue_log_scale_m_s
    )

    result[
        "vibration_feat_impact_log"
    ] = np.log1p(
        impact / impact_log_scale_m_s2
    )

    # --------------------------------------------------
    # 5. Measurement indicators
    # --------------------------------------------------

    result[
        "vibration_feat_fatigue_zero_flag"
    ] = nullable_indicator(
        fatigue.eq(0),
        fatigue.notna()
    )

    result[
        "vibration_feat_impact_zero_flag"
    ] = nullable_indicator(
        impact.eq(0),
        impact.notna()
    )

    result[
        "vibration_feat_fatigue_raw_negative_flag"
    ] = nullable_indicator(
        raw_fatigue.lt(0),
        raw_fatigue.notna()
    )

    result[
        "vibration_feat_impact_raw_negative_flag"
    ] = nullable_indicator(
        raw_impact.lt(0),
        raw_impact.notna()
    )

    # --------------------------------------------------
    # 6. Measurement availability
    # --------------------------------------------------

    result[
        "vibration_feat_fatigue_available_flag"
    ] = fatigue.notna()

    result[
        "vibration_feat_impact_available_flag"
    ] = impact.notna()

    result[
        "vibration_feat_both_available_flag"
    ] = (
        fatigue.notna()
        & impact.notna()
    )

    # These flags describe the inputs actually used
    # by this module, not unused upstream columns.

    result[
        "vibration_feat_input_imputed_flag"
    ] = False

    result[
        "vibration_feat_uses_offline_reconstruction"
    ] = False

    result[
        "vibration_feat_availability"
    ] = calculate_feature_availability(
        result,
        VIBRATION_FEATURE_COLUMNS
    )

    result["vibration_feat_mode"] = mode

    # --------------------------------------------------
    # 7. Integrity validation
    # --------------------------------------------------

    validate_feature_output(
        original=df,
        featured=result,
        feature_columns=new_columns
    )

    return result


def summarize_vibration_features(df):

    require_columns(
        df,
        VIBRATION_FEATURE_COLUMNS
    )

    records = []

    for column in VIBRATION_FEATURE_COLUMNS:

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
                100.0 * len(valid) / len(df)
                if len(df) else np.nan
            ),

            "mean": valid.mean(),
            "std": valid.std(),
            "minimum": valid.min(),
            "q01": valid.quantile(0.01),
            "q25": valid.quantile(0.25),
            "median": valid.median(),
            "q75": valid.quantile(0.75),
            "q95": valid.quantile(0.95),
            "q99": valid.quantile(0.99),
            "q999": valid.quantile(0.999),
            "maximum": valid.max(),
            "unique_values": valid.nunique(),
            "zero_observations": int(
                valid.eq(0).sum()
            )
        })

    return pd.DataFrame(records)