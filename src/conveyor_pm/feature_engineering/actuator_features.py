
"""
Linear actuator feature engineering.

PIM_CovRet physics-informed predictive maintenance.

Actuator measurements are optional.

No artificial actuator measurements are generated.
No mechanical reference parameters are fitted here.
"""

import numpy as np
import pandas as pd

from .feature_utils import (
    require_columns,
    get_sensor_values,
    backward_derivative,
    validate_temporal_input,
    validate_feature_output,
    calculate_feature_availability
)


ACTUATOR_FEATURE_COLUMNS = [
    "act_feat_position_mm",
    "act_feat_force_n",
    "act_feat_relative_position_mm",
    "act_feat_displacement_increment_mm",
    "act_feat_velocity_mm_s",
    "act_feat_acceleration_mm_s2",
    "act_feat_force_increment_n",
    "act_feat_force_rate_n_s",
    "act_feat_absolute_velocity_mm_s",
    "act_feat_absolute_force_rate_n_s",
    "act_feat_incremental_stiffness_n_mm",
    "act_feat_incremental_work_j",
    "act_feat_mechanical_power_w",
    "act_feat_absolute_mechanical_power_w",
    "act_feat_belt_tension_n"
]


ACTUATOR_QUALITY_COLUMNS = [
    "act_feat_position_channel_present",
    "act_feat_force_channel_present",
    "act_feat_position_available_flag",
    "act_feat_force_available_flag",
    "act_feat_both_inputs_available_flag",
    "act_feat_motion_flag",
    "act_feat_stiffness_available_flag",
    "act_feat_reference_available_flag",
    "act_feat_position_imputed_flag",
    "act_feat_force_imputed_flag",
    "act_feat_tension_imputed_flag",
    "act_feat_input_imputed_flag",
    "act_feat_uses_offline_reconstruction",
    "act_feat_availability",
    "act_feat_mode"
]


def finite_numeric(series):

    return pd.to_numeric(
        series,
        errors="coerce"
    ).astype(float).replace(
        [np.inf, -np.inf],
        np.nan
    )


def optional_sensor_values(
    df,
    column,
    mode
):
    """
    Return sensor values and provenance.

    A missing sensor channel produces NaN values,
    not zero-valued measurements.
    """

    suffix = (
        "_valid"
        if mode == "causal"
        else "_corrected"
    )

    selected_column = f"{column}{suffix}"

    channel_present = (
        column in df.columns
        or f"{column}_valid" in df.columns
        or f"{column}_corrected" in df.columns
    )

    values = pd.Series(
        np.nan,
        index=df.index,
        dtype=float
    )

    imputed = pd.Series(
        False,
        index=df.index,
        dtype=bool
    )

    if not channel_present:

        return values, imputed, False

    # Do not silently substitute raw or offline
    # measurements in causal mode.
    require_columns(
        df,
        [column, selected_column]
    )

    values = finite_numeric(
        get_sensor_values(
            df,
            column,
            mode
        )
    )

    if mode == "offline":

        flag_column = f"{column}_imputed_flag"

        require_columns(
            df,
            [flag_column]
        )

        if df[flag_column].isna().any():

            raise ValueError(
                f"Missing imputation provenance: "
                f"{flag_column}"
            )

        imputed = (
            df[flag_column].astype(bool)
            & values.notna()
        )

    return values, imputed, True


def generate_actuator_features(
    df,
    mode="causal",
    position_column="actuator_position_mm",
    force_column="actuator_force_n",
    tension_column="belt_tension_n",
    timestamp_column="timestamp",
    segment_column="segment_id",
    sampling_interval_seconds=1.0,
    reference_position_mm=None,
    minimum_displacement_mm=0.01,
    motion_threshold_mm_s=0.01,
    allow_missing_actuator=True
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
        not np.isfinite(minimum_displacement_mm)
        or minimum_displacement_mm <= 0
    ):

        raise ValueError(
            "Minimum displacement must be positive."
        )

    if (
        not np.isfinite(motion_threshold_mm_s)
        or motion_threshold_mm_s < 0
    ):

        raise ValueError(
            "Motion threshold must be nonnegative."
        )

    if (
        reference_position_mm is not None
        and not np.isfinite(reference_position_mm)
    ):

        raise ValueError(
            "Reference position must be finite."
        )

    timestamps = validate_temporal_input(
        df,
        timestamp_column,
        segment_column
    )

    new_columns = (
        ACTUATOR_FEATURE_COLUMNS
        + ACTUATOR_QUALITY_COLUMNS
    )

    collisions = [
        column for column in new_columns
        if column in df.columns
    ]

    if collisions:

        raise ValueError(
            f"Actuator features already exist: "
            f"{collisions}"
        )

    result = df.copy()

    # --------------------------------------------------
    # 1. Sensor selection
    # --------------------------------------------------

    position, position_imputed, position_present = (
        optional_sensor_values(
            df,
            position_column,
            mode
        )
    )

    force, force_imputed, force_present = (
        optional_sensor_values(
            df,
            force_column,
            mode
        )
    )

    tension, tension_imputed, _ = (
        optional_sensor_values(
            df,
            tension_column,
            mode
        )
    )

    if not allow_missing_actuator:

        if not (
            position_present
            and force_present
        ):

            raise ValueError(
                "Both actuator channels are required."
            )

    result["act_feat_position_mm"] = position

    result["act_feat_force_n"] = force

    result["act_feat_belt_tension_n"] = tension

    # --------------------------------------------------
    # 2. Reference-relative displacement
    # --------------------------------------------------

    if reference_position_mm is None:

        result[
            "act_feat_relative_position_mm"
        ] = np.nan

    else:

        result[
            "act_feat_relative_position_mm"
        ] = (
            position
            - reference_position_mm
        )

    # --------------------------------------------------
    # 3. Temporal derivatives
    # --------------------------------------------------

    def derivative(series):

        return backward_derivative(
            df,
            series,
            timestamp_column=timestamp_column,
            segment_column=segment_column,
            sampling_interval_seconds=(
                sampling_interval_seconds
            )
        )

    velocity = derivative(position)

    acceleration = derivative(velocity)

    force_rate = derivative(force)

    displacement_increment = (
        velocity * sampling_interval_seconds
    )

    force_increment = (
        force_rate * sampling_interval_seconds
    )

    result[
        "act_feat_displacement_increment_mm"
    ] = displacement_increment

    result[
        "act_feat_velocity_mm_s"
    ] = velocity

    result[
        "act_feat_acceleration_mm_s2"
    ] = acceleration

    result[
        "act_feat_force_increment_n"
    ] = force_increment

    result[
        "act_feat_force_rate_n_s"
    ] = force_rate

    result[
        "act_feat_absolute_velocity_mm_s"
    ] = velocity.abs()

    result[
        "act_feat_absolute_force_rate_n_s"
    ] = force_rate.abs()

    # --------------------------------------------------
    # 4. Apparent incremental stiffness
    # --------------------------------------------------

    valid_displacement = (
        displacement_increment.abs()
        .ge(minimum_displacement_mm)
    )

    denominator = displacement_increment.where(
        valid_displacement
    )

    stiffness = finite_numeric(
        force_increment / denominator
    )

    result[
        "act_feat_incremental_stiffness_n_mm"
    ] = stiffness

    # --------------------------------------------------
    # 5. Mechanical work and power
    # --------------------------------------------------

    # Recover the previous force only where a valid
    # consecutive force increment exists.
    previous_force = (
        force - force_increment
    )

    mean_interval_force = (
        force + previous_force
    ) / 2.0

    incremental_work = (
        mean_interval_force
        * displacement_increment
        / 1000.0
    )

    mechanical_power = (
        incremental_work
        / sampling_interval_seconds
    )

    result[
        "act_feat_incremental_work_j"
    ] = incremental_work

    result[
        "act_feat_mechanical_power_w"
    ] = mechanical_power

    result[
        "act_feat_absolute_mechanical_power_w"
    ] = mechanical_power.abs()

    # --------------------------------------------------
    # 6. Measurement availability
    # --------------------------------------------------

    result[
        "act_feat_position_channel_present"
    ] = position_present

    result[
        "act_feat_force_channel_present"
    ] = force_present

    result[
        "act_feat_position_available_flag"
    ] = position.notna()

    result[
        "act_feat_force_available_flag"
    ] = force.notna()

    result[
        "act_feat_both_inputs_available_flag"
    ] = (
        position.notna()
        & force.notna()
    )

    # Unknown motion must not be interpreted
    # as a stationary actuator.
    motion = (
        velocity.abs()
        .gt(motion_threshold_mm_s)
        .astype("boolean")
    )

    motion = motion.mask(
        velocity.isna(),
        pd.NA
    )

    result[
        "act_feat_motion_flag"
    ] = motion

    result[
        "act_feat_stiffness_available_flag"
    ] = stiffness.notna()

    result[
        "act_feat_reference_available_flag"
    ] = reference_position_mm is not None

    # --------------------------------------------------
    # 7. Reconstruction provenance
    # --------------------------------------------------

    result[
        "act_feat_position_imputed_flag"
    ] = position_imputed

    result[
        "act_feat_force_imputed_flag"
    ] = force_imputed

    result[
        "act_feat_tension_imputed_flag"
    ] = tension_imputed

    input_imputed = (
        position_imputed
        | force_imputed
        | tension_imputed
    )

    result[
        "act_feat_input_imputed_flag"
    ] = input_imputed

    # Acceleration depends on up to three
    # consecutive position observations.
    work = pd.DataFrame({
        "segment": df[segment_column],
        "timestamp": timestamps,
        "position_imputed": position_imputed,
        "force_imputed": force_imputed,
        "input_imputed": input_imputed
    }).sort_values(
        ["segment", "timestamp"],
        kind="stable"
    )

    grouped = work.groupby(
        "segment",
        sort=False,
        observed=True
    )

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

    previous_position_imputed = grouped[
        "position_imputed"
    ].shift(
        1,
        fill_value=False
    )

    previous_force_imputed = grouped[
        "force_imputed"
    ].shift(
        1,
        fill_value=False
    )

    position_imputed_two_steps = grouped[
        "position_imputed"
    ].shift(
        2,
        fill_value=False
    )

    previous_dt = grouped[
        "timestamp"
    ].shift(1) - grouped[
        "timestamp"
    ].shift(2)

    previous_consecutive = pd.Series(
        np.isclose(
            previous_dt.dt.total_seconds()
            .to_numpy(),
            sampling_interval_seconds,
            rtol=0,
            atol=1e-6
        ),
        index=work.index
    )

    dependency = (
        work["input_imputed"]
        | (
            consecutive
            & (
                previous_position_imputed
                | previous_force_imputed
            )
        )
        | (
            consecutive
            & previous_consecutive
            & position_imputed_two_steps
        )
    )

    result[
        "act_feat_uses_offline_reconstruction"
    ] = dependency.reindex(df.index)

    # --------------------------------------------------
    # 8. Feature availability
    # --------------------------------------------------

    result[
        "act_feat_availability"
    ] = calculate_feature_availability(
        result,
        ACTUATOR_FEATURE_COLUMNS
    )

    result[
        "act_feat_mode"
    ] = mode

    # --------------------------------------------------
    # 9. Integrity validation
    # --------------------------------------------------

    validate_feature_output(
        original=df,
        featured=result,
        feature_columns=new_columns
    )

    return result


def summarize_actuator_features(df):

    require_columns(
        df,
        ACTUATOR_FEATURE_COLUMNS
    )

    records = []

    for column in ACTUATOR_FEATURE_COLUMNS:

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