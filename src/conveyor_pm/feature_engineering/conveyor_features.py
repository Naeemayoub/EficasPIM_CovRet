
"""
Physics-informed conveyor mechanical features.

PIM_CovRet predictive maintenance framework.

Measured speed relationships are distinguished
from calibrated transmission and belt-slip models.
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


CONVEYOR_FEATURE_COLUMNS = [
    "conveyor_feat_encoder_abs_rpm",
    "conveyor_feat_omega_rad_s",
    "conveyor_feat_alpha_rad_s2",
    "conveyor_feat_jerk_rad_s3",
    "conveyor_feat_encoder_rate_rpm_s",
    "conveyor_feat_encoder_abs_rate_rpm_s",
    "conveyor_feat_speed_ratio",
    "conveyor_feat_transfer_coefficient",
    "conveyor_feat_ratio_rate_s_inv",
    "conveyor_feat_direction_agreement_flag",
    "conveyor_feat_encoder_running_flag",
    "conveyor_feat_motor_encoder_state_mismatch_flag"
]


CONVEYOR_CALIBRATED_COLUMNS = [
    "conveyor_feat_expected_encoder_rpm",
    "conveyor_feat_encoder_residual_rpm",
    "conveyor_feat_relative_speed_deficit",
    "conveyor_feat_linear_speed_m_s"
]


CONVEYOR_QUALITY_COLUMNS = [
    "conveyor_feat_input_available_count",
    "conveyor_feat_input_coverage",
    "conveyor_feat_input_imputed_count",
    "conveyor_feat_uses_offline_reconstruction",
    "conveyor_feat_availability",
    "conveyor_feat_mode"
]


def validate_positive(value, name):

    value = float(value)

    if not np.isfinite(value) or value <= 0:
        raise ValueError(
            f"{name} must be finite and positive."
        )

    return value


def generate_conveyor_features(
    df,
    mode="causal",
    motor_speed_column="motor_speed_rpm",
    encoder_speed_column="encoder_rpm",
    timestamp_column="timestamp",
    segment_column="segment_id",
    sampling_interval_seconds=1.0,
    minimum_motor_speed_rpm=5.0,
    minimum_encoder_speed_rpm=5.0,
    transmission_ratio=None,
    pulley_diameter_m=None,
    transmission_direction_sign=1
):

    if mode not in ("causal", "offline"):
        raise ValueError(
            f"Unsupported mode: {mode}"
        )

    sampling_interval_seconds = validate_positive(
        sampling_interval_seconds,
        "sampling_interval_seconds"
    )

    minimum_motor_speed_rpm = validate_positive(
        minimum_motor_speed_rpm,
        "minimum_motor_speed_rpm"
    )

    minimum_encoder_speed_rpm = validate_positive(
        minimum_encoder_speed_rpm,
        "minimum_encoder_speed_rpm"
    )

    if transmission_ratio is not None:
        transmission_ratio = validate_positive(
            transmission_ratio,
            "transmission_ratio"
        )

    if pulley_diameter_m is not None:
        pulley_diameter_m = validate_positive(
            pulley_diameter_m,
            "pulley_diameter_m"
        )

    if transmission_direction_sign not in (-1, 1):
        raise ValueError(
            "transmission_direction_sign must be -1 or 1."
        )

    timestamps = validate_temporal_input(
        df,
        timestamp_column,
        segment_column
    )

    new_columns = (
        CONVEYOR_FEATURE_COLUMNS
        + CONVEYOR_CALIBRATED_COLUMNS
        + CONVEYOR_QUALITY_COLUMNS
    )

    collisions = [
        c for c in new_columns
        if c in df.columns
    ]

    if collisions:
        raise ValueError(
            f"Conveyor features already exist: {collisions}"
        )

    result = df.copy()

    # --------------------------------------------------
    # 1. Sensor inputs
    # --------------------------------------------------

    motor = get_sensor_values(
        df,
        motor_speed_column,
        mode
    )

    encoder = get_sensor_values(
        df,
        encoder_speed_column,
        mode
    )

    motor_abs = motor.abs()
    encoder_abs = encoder.abs()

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

    # --------------------------------------------------
    # 2. Encoder rotational dynamics
    # --------------------------------------------------

    omega = rpm_to_rad_s(encoder)
    alpha = derivative(omega)
    jerk = derivative(alpha)

    result["conveyor_feat_encoder_abs_rpm"] = (
        encoder_abs
    )

    result["conveyor_feat_omega_rad_s"] = omega

    result["conveyor_feat_alpha_rad_s2"] = alpha

    result["conveyor_feat_jerk_rad_s3"] = jerk

    result["conveyor_feat_encoder_rate_rpm_s"] = (
        derivative(encoder)
    )

    result[
        "conveyor_feat_encoder_abs_rate_rpm_s"
    ] = derivative(encoder_abs)

    # --------------------------------------------------
    # 3. Measured speed relationships
    # --------------------------------------------------

    motor_running = (
        motor_abs.gt(minimum_motor_speed_rpm)
    )

    encoder_running = (
        encoder_abs.gt(minimum_encoder_speed_rpm)
    )

    paired = motor.notna() & encoder.notna()

    both_running = (
        paired
        & motor_running
        & encoder_running
    )

    ratio = safe_divide(
        motor_abs,
        encoder_abs,
        minimum_absolute_denominator=(
            minimum_encoder_speed_rpm
        )
    ).where(both_running)

    # A stopped encoder can yield a valid zero
    # transfer coefficient when the motor is running.

    transfer = safe_divide(
        encoder_abs,
        motor_abs,
        minimum_absolute_denominator=(
            minimum_motor_speed_rpm
        )
    ).where(paired & motor_running)

    result["conveyor_feat_speed_ratio"] = ratio

    result[
        "conveyor_feat_transfer_coefficient"
    ] = transfer

    result[
        "conveyor_feat_ratio_rate_s_inv"
    ] = derivative(ratio)

    # --------------------------------------------------
    # 4. Direction and operating-state indicators
    # --------------------------------------------------

    direction = pd.Series(
        pd.NA,
        index=df.index,
        dtype="boolean"
    )

    direction.loc[both_running] = (
        np.sign(motor.loc[both_running])
        == np.sign(encoder.loc[both_running])
    )

    result[
        "conveyor_feat_direction_agreement_flag"
    ] = direction

    running_flag = pd.Series(
        pd.NA,
        index=df.index,
        dtype="boolean"
    )

    running_flag.loc[encoder.notna()] = (
        encoder_running.loc[encoder.notna()]
    )

    result[
        "conveyor_feat_encoder_running_flag"
    ] = running_flag

    mismatch = pd.Series(
        pd.NA,
        index=df.index,
        dtype="boolean"
    )

    mismatch.loc[paired] = (
        motor_running.loc[paired]
        != encoder_running.loc[paired]
    )

    result[
        "conveyor_feat_motor_encoder_state_mismatch_flag"
    ] = mismatch

    # --------------------------------------------------
    # 5. Calibrated mechanical features
    # --------------------------------------------------

    for column in CONVEYOR_CALIBRATED_COLUMNS:
        result[column] = np.nan

    if transmission_ratio is not None:

        expected = (
            transmission_direction_sign
            * motor
            / transmission_ratio
        )

        residual = encoder - expected

        relative_deficit = safe_divide(
            expected.abs() - encoder_abs,
            expected.abs(),
            minimum_absolute_denominator=(
                minimum_motor_speed_rpm
                / transmission_ratio
            )
        ).where(paired & motor_running)

        result[
            "conveyor_feat_expected_encoder_rpm"
        ] = expected

        result[
            "conveyor_feat_encoder_residual_rpm"
        ] = residual

        result[
            "conveyor_feat_relative_speed_deficit"
        ] = relative_deficit

    if pulley_diameter_m is not None:

        result[
            "conveyor_feat_linear_speed_m_s"
        ] = (
            np.pi
            * pulley_diameter_m
            * encoder
            / 60.0
        )

    # --------------------------------------------------
    # 6. Input availability
    # --------------------------------------------------

    input_count = (
        motor.notna().astype("int8")
        + encoder.notna().astype("int8")
    )

    result[
        "conveyor_feat_input_available_count"
    ] = input_count

    result[
        "conveyor_feat_input_coverage"
    ] = input_count / 2.0

    # --------------------------------------------------
    # 7. Reconstruction provenance
    # --------------------------------------------------

    imputed_count = pd.Series(
        0,
        index=df.index,
        dtype="int8"
    )

    dependency = pd.Series(
        False,
        index=df.index,
        dtype=bool
    )

    if mode == "offline":

        flag_columns = [
            f"{motor_speed_column}_imputed_flag",
            f"{encoder_speed_column}_imputed_flag"
        ]

        require_columns(df, flag_columns)

        if df[flag_columns].isna().any().any():
            raise ValueError(
                "Missing conveyor imputation flags."
            )

        imputed_count = (
            df[flag_columns]
            .astype(bool)
            .sum(axis=1)
            .astype("int8")
        )

        work = pd.DataFrame({
            "segment": df[segment_column],
            "timestamp": timestamps,
            "imputed": imputed_count.gt(0)
        }).sort_values(
            ["segment", "timestamp"],
            kind="stable"
        )

        grouped = work.groupby(
            "segment",
            sort=False,
            observed=True
        )

        previous = grouped["imputed"].shift(
            1,
            fill_value=False
        )

        previous_two = grouped["imputed"].shift(
            2,
            fill_value=False
        )

        dt = grouped[
            "timestamp"
        ].diff().dt.total_seconds()

        previous_dt = dt.groupby(
            work["segment"],
            observed=True
        ).shift(1)

        consecutive = pd.Series(
            np.isclose(
                dt.to_numpy(),
                sampling_interval_seconds,
                rtol=0,
                atol=1e-6
            ),
            index=work.index
        )

        consecutive_two = pd.Series(
            np.isclose(
                previous_dt.to_numpy(),
                sampling_interval_seconds,
                rtol=0,
                atol=1e-6
            ),
            index=work.index
        )

        dependency = (
            work["imputed"]
            | (previous & consecutive)
            | (
                previous_two
                & consecutive
                & consecutive_two
            )
        ).reindex(df.index)

    result[
        "conveyor_feat_input_imputed_count"
    ] = imputed_count

    result[
        "conveyor_feat_uses_offline_reconstruction"
    ] = dependency

    # --------------------------------------------------
    # 8. Feature availability
    # --------------------------------------------------

    # Exclude unconfigured calibrated features
    # from the availability denominator.

    active_columns = list(
        CONVEYOR_FEATURE_COLUMNS
    )

    if transmission_ratio is not None:
        active_columns.extend(
            CONVEYOR_CALIBRATED_COLUMNS[:3]
        )

    if pulley_diameter_m is not None:
        active_columns.append(
            "conveyor_feat_linear_speed_m_s"
        )

    result[
        "conveyor_feat_availability"
    ] = calculate_feature_availability(
        result,
        active_columns
    )

    result["conveyor_feat_mode"] = mode

    # --------------------------------------------------
    # 9. Final integrity checks
    # --------------------------------------------------

    validate_feature_output(
        original=df,
        featured=result,
        feature_columns=new_columns
    )

    return result


def summarize_conveyor_features(df):

    columns = (
        CONVEYOR_FEATURE_COLUMNS
        + CONVEYOR_CALIBRATED_COLUMNS
    )

    require_columns(df, columns)

    records = []

    for column in columns:

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        ).astype(float)

        valid = values.dropna()

        records.append({
            "feature": column,
            "total_rows": len(df),
            "available_rows": len(valid),
            "missing_rows": len(df) - len(valid),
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