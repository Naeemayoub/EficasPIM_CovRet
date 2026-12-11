
"""
Physics-informed motor feature engineering.

PIM_CovRet predictive maintenance framework.

Supports:
    - Offline reconstructed sensor inputs
    - Causal measured sensor inputs
    - Segment-aware temporal derivatives
    - Electrical loading proxies
    - Feature availability indicators

No reference model fitting or normalization.
"""

import numpy as np
import pandas as pd

from .feature_utils import (
    require_columns,
    get_sensor_values,
    safe_divide,
    rpm_to_rad_s,
    backward_derivative,
    validate_temporal_input,
    validate_feature_output,
    calculate_feature_availability
)


MOTOR_FEATURE_COLUMNS = [

    "motor_feat_speed_abs_rpm",

    "motor_feat_omega_rad_s",

    "motor_feat_omega_abs_rad_s",

    "motor_feat_alpha_rad_s2",

    "motor_feat_jerk_rad_s3",

    "motor_feat_speed_rate_rpm_s",

    "motor_feat_speed_abs_rate_rpm_s",

    "motor_feat_ui_proxy_va",

    "motor_feat_vf_ratio_v_hz",

    "motor_feat_nf_ratio_rpm_hz",

    "motor_feat_current_rate_a_s",

    "motor_feat_voltage_rate_v_s",

    "motor_feat_frequency_rate_hz_s",

    "motor_feat_ui_rate_va_s",

    "motor_feat_frequency_abs_hz",

    "motor_feat_running_flag",

    "motor_feat_direction_consistency_flag"
]


MOTOR_QUALITY_COLUMNS = [

    "motor_feat_input_available_count",

    "motor_feat_input_coverage",

    "motor_feat_input_imputed_count",

    "motor_feat_uses_offline_reconstruction",

    "motor_feat_availability",

    "motor_feat_mode"
]


# ======================================================
# 1. CONFIGURATION VALIDATION
# ======================================================

def validate_motor_settings(
    mode,
    stopped_threshold_rpm,
    minimum_frequency_hz,
    sampling_interval_seconds
):

    if mode not in ["offline", "causal"]:

        raise ValueError(
            f"Unsupported feature mode: {mode}"
        )

    settings = {

        "stopped_threshold_rpm":
            stopped_threshold_rpm,

        "minimum_frequency_hz":
            minimum_frequency_hz,

        "sampling_interval_seconds":
            sampling_interval_seconds
    }

    for name, value in settings.items():

        if not np.isfinite(value):

            raise ValueError(
                f"{name} must be finite."
            )

        if value <= 0:

            raise ValueError(
                f"{name} must be positive."
            )


# ======================================================
# 2. COMPLETE MOTOR FEATURE GENERATION
# ======================================================

def generate_motor_features(

    df,

    mode="causal",

    speed_column="motor_speed_rpm",

    voltage_column="motor_voltage_v",

    current_column="motor_current_a",

    frequency_column="motor_frequency_hz",

    timestamp_column="timestamp",

    segment_column="segment_id",

    sampling_interval_seconds=1.0,

    stopped_threshold_rpm=5.0,

    minimum_frequency_hz=0.5

):

    validate_motor_settings(

        mode,

        stopped_threshold_rpm,

        minimum_frequency_hz,

        sampling_interval_seconds
    )

    validate_temporal_input(

        df,

        timestamp_column,

        segment_column
    )

    all_new_columns = (

        MOTOR_FEATURE_COLUMNS

        + MOTOR_QUALITY_COLUMNS
    )

    collisions = [

        column

        for column in all_new_columns

        if column in df.columns
    ]

    if collisions:

        raise ValueError(

            "Motor features already exist: "

            f"{collisions}"
        )

    result = df.copy()

    # ==================================================
    # 3. SENSOR INPUTS
    # ==================================================

    speed = get_sensor_values(
        df,
        speed_column,
        mode
    )

    voltage = get_sensor_values(
        df,
        voltage_column,
        mode
    )

    current = get_sensor_values(
        df,
        current_column,
        mode
    )

    frequency = get_sensor_values(
        df,
        frequency_column,
        mode
    )

    # Negative voltage and current are not accepted
    # by the existing synchronization validity policy.

    voltage = voltage.where(
        voltage.ge(0)
    )

    current = current.where(
        current.ge(0)
    )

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

    # ==================================================
    # 4. ROTATIONAL FEATURES
    # ==================================================

    speed_abs = speed.abs()

    omega = rpm_to_rad_s(speed)

    alpha = derivative(omega)

    jerk = derivative(alpha)

    result["motor_feat_speed_abs_rpm"] = (
        speed_abs
    )

    result["motor_feat_omega_rad_s"] = (
        omega
    )

    result["motor_feat_omega_abs_rad_s"] = (
        omega.abs()
    )

    result["motor_feat_alpha_rad_s2"] = (
        alpha
    )

    result["motor_feat_jerk_rad_s3"] = (
        jerk
    )

    result["motor_feat_speed_rate_rpm_s"] = (
        derivative(speed)
    )

    result["motor_feat_speed_abs_rate_rpm_s"] = (
        derivative(speed_abs)
    )

    # ==================================================
    # 5. ELECTRICAL FEATURES
    # ==================================================

    electrical_proxy = (

        voltage * current

    ).replace(

        [np.inf, -np.inf],

        np.nan
    )

    result["motor_feat_ui_proxy_va"] = (
        electrical_proxy
    )

    result["motor_feat_vf_ratio_v_hz"] = (

        safe_divide(

            voltage,

            frequency.abs(),

            minimum_absolute_denominator=(
                minimum_frequency_hz
            )
        )
    )

    result["motor_feat_nf_ratio_rpm_hz"] = (

        safe_divide(

            speed,

            frequency,

            minimum_absolute_denominator=(
                minimum_frequency_hz
            )
        )
    )

    result["motor_feat_frequency_abs_hz"] = (
        frequency.abs()
    )

    # ==================================================
    # 6. ELECTRICAL TEMPORAL FEATURES
    # ==================================================

    result["motor_feat_current_rate_a_s"] = (
        derivative(current)
    )

    result["motor_feat_voltage_rate_v_s"] = (
        derivative(voltage)
    )

    result["motor_feat_frequency_rate_hz_s"] = (
        derivative(frequency)
    )

    result["motor_feat_ui_rate_va_s"] = (
        derivative(electrical_proxy)
    )

    # ==================================================
    # 7. MOTOR RUNNING INDICATOR
    # ==================================================

    running = pd.Series(

        pd.NA,

        index=df.index,

        dtype="boolean"
    )

    known_speed = speed.notna()

    running.loc[known_speed] = (

        speed_abs.loc[known_speed]

        .gt(stopped_threshold_rpm)
    )

    result["motor_feat_running_flag"] = (
        running
    )

    # ==================================================
    # 8. DIRECTION CONSISTENCY
    # ==================================================

    direction_consistency = pd.Series(

        pd.NA,

        index=df.index,

        dtype="boolean"
    )

    eligible_direction = (

        speed.notna()

        & frequency.notna()

        & speed_abs.gt(
            stopped_threshold_rpm
        )

        & frequency.abs().ge(
            minimum_frequency_hz
        )
    )

    direction_consistency.loc[
        eligible_direction
    ] = (

        np.sign(
            speed.loc[eligible_direction]
        )

        ==

        np.sign(
            frequency.loc[eligible_direction]
        )
    )

    result[
        "motor_feat_direction_consistency_flag"
    ] = direction_consistency

    # ==================================================
    # 9. INPUT QUALITY INDICATORS
    # ==================================================

    inputs = pd.DataFrame({

        "speed": speed,

        "voltage": voltage,

        "current": current,

        "frequency": frequency

    })

    available_count = (

        inputs.notna()

        .sum(axis=1)

        .astype("int8")
    )

    result[
        "motor_feat_input_available_count"
    ] = available_count

    result["motor_feat_input_coverage"] = (

        available_count / 4.0
    )

    # ==================================================
    # 10. RECONSTRUCTION PROVENANCE
    # ==================================================

    if mode == "offline":

        sensor_names = [

            speed_column,

            voltage_column,

            current_column,

            frequency_column
        ]

        flag_columns = [

            f"{sensor}_imputed_flag"

            for sensor in sensor_names
        ]

        require_columns(
            df,
            flag_columns
        )

        if df[flag_columns].isna().any().any():

            raise ValueError(
                "Missing motor imputation flags."
            )

        imputed_count = (

            df[flag_columns]

            .astype(bool)

            .sum(axis=1)

            .astype("int8")
        )

    else:

        imputed_count = pd.Series(

            0,

            index=df.index,

            dtype="int8"
        )

    result[
        "motor_feat_input_imputed_count"
    ] = imputed_count

    # Offline temporal features can depend on
    # reconstructed inputs from previous bins.
    # Angular jerk has a three-bin dependency.

    if mode == "offline":

        provenance = pd.DataFrame({

            "segment": df[segment_column],

            "timestamp": pd.to_datetime(
                df[timestamp_column],
                utc=True
            ),

            "imputed": imputed_count.gt(0)

        }).sort_values(

            ["segment", "timestamp"],

            kind="stable"
        )

        grouped = provenance.groupby(
            "segment",
            sort=False,
            observed=True
        )

        previous = grouped[
            "imputed"
        ].shift(
            1,
            fill_value=False
        )

        previous_two = grouped[
            "imputed"
        ].shift(
            2,
            fill_value=False
        )

        dt = grouped[
            "timestamp"
        ].diff().dt.total_seconds()

        previous_dt = dt.groupby(
            provenance["segment"],
            observed=True
        ).shift(1)

        consecutive = pd.Series(

            np.isclose(
                dt.to_numpy(),
                sampling_interval_seconds,
                rtol=0,
                atol=1e-6
            ),

            index=provenance.index
        )

        consecutive_two = pd.Series(

            np.isclose(
                previous_dt.to_numpy(),
                sampling_interval_seconds,
                rtol=0,
                atol=1e-6
            ),

            index=provenance.index
        )

        uses_reconstruction = (

            provenance["imputed"]

            | (previous & consecutive)

            | (
                previous_two
                & consecutive
                & consecutive_two
            )

        ).reindex(df.index)

    else:

        uses_reconstruction = pd.Series(

            False,

            index=df.index
        )

    result[
        "motor_feat_uses_offline_reconstruction"
    ] = uses_reconstruction

    # ==================================================
    # 11. FEATURE AVAILABILITY
    # ==================================================

    result["motor_feat_availability"] = (

        calculate_feature_availability(

            result,

            MOTOR_FEATURE_COLUMNS
        )
    )

    result["motor_feat_mode"] = mode

    # ==================================================
    # 12. FINAL FEATURE VALIDATION
    # ==================================================

    validate_feature_output(

        original=df,

        featured=result,

        feature_columns=all_new_columns
    )

    return result


# ======================================================
# 13. MOTOR FEATURE SUMMARY
# ======================================================

def summarize_motor_features(df):

    require_columns(

        df,

        MOTOR_FEATURE_COLUMNS
    )

    records = []

    for column in MOTOR_FEATURE_COLUMNS:

        values = pd.to_numeric(

            df[column],

            errors="coerce"

        ).astype(float)

        valid = values.dropna()

        records.append({

            "feature": column,

            "total_rows": len(df),

            "available_rows": len(valid),

            "missing_rows": (
                len(df) - len(valid)
            ),

            "coverage_pct": (
                100.0 * len(valid) / len(df)
            ),

            "mean": valid.mean(),

            "std": valid.std(),

            "minimum": valid.min(),

            "q01": valid.quantile(0.01),

            "q25": valid.quantile(0.25),

            "median": valid.median(),

            "q75": valid.quantile(0.75),

            "q99": valid.quantile(0.99),

            "maximum": valid.max(),

            "unique_values": valid.nunique()
        })

    return pd.DataFrame(records)