
"""
Operating regime identification for PIM_CovRet.

All derivatives use backward differences.

Operating regimes:
    stopped
    startup
    acceleration
    steady_state
    deceleration
    shutdown
    reversal
    unknown

Original sensor measurements are preserved.
"""

import numpy as np
import pandas as pd


RPM_TO_RAD_S = 2.0 * np.pi / 60.0


def identify_operating_conditions(
    df,
    motor_speed_column="motor_speed_rpm_corrected",
    encoder_speed_column="encoder_rpm_corrected",
    timestamp_column="timestamp",
    segment_column="segment_id",
    sampling_interval_seconds=1.0,
    stopped_threshold_rpm=5.0,
    acceleration_threshold_rpm_s=10.0,
    deceleration_threshold_rpm_s=-10.0,
    startup_duration_seconds=5.0,
    allow_imputed_speed=False
):

    # ==================================================
    # 1. INPUT VALIDATION
    # ==================================================

    required = [
        timestamp_column,
        segment_column,
        motor_speed_column,
        encoder_speed_column
    ]

    if not allow_imputed_speed:
        required.extend([
            "motor_speed_rpm_imputed_flag",
            "encoder_rpm_imputed_flag"
        ])

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise KeyError(
            f"Missing operating condition columns: "
            f"{missing}"
        )

    parameters = [
        sampling_interval_seconds,
        stopped_threshold_rpm,
        acceleration_threshold_rpm_s,
        deceleration_threshold_rpm_s,
        startup_duration_seconds
    ]

    if not np.isfinite(parameters).all():
        raise ValueError(
            "Operating thresholds must be finite."
        )

    if sampling_interval_seconds <= 0:
        raise ValueError(
            "Sampling interval must be positive."
        )

    if stopped_threshold_rpm < 0:
        raise ValueError(
            "Stopped threshold cannot be negative."
        )

    if acceleration_threshold_rpm_s <= 0:
        raise ValueError(
            "Acceleration threshold must be positive."
        )

    if deceleration_threshold_rpm_s >= 0:
        raise ValueError(
            "Deceleration threshold must be negative."
        )

    if startup_duration_seconds < 0:
        raise ValueError(
            "Startup duration cannot be negative."
        )

    if not df.index.is_unique:
        raise ValueError(
            "DataFrame index must be unique."
        )

    result = df.copy()

    if result[segment_column].isna().any():
        raise ValueError(
            "Missing segment identifiers."
        )

    timestamps = pd.to_datetime(
        result[timestamp_column],
        utc=True,
        errors="raise"
    )

    if timestamps.isna().any():
        raise ValueError(
            "Missing timestamps."
        )

    keys = pd.DataFrame({
        "segment": result[segment_column],
        "timestamp": timestamps
    })

    if keys.duplicated().any():
        raise ValueError(
            "Duplicate segment-timestamp keys."
        )

    # ==================================================
    # 2. SELECT RELIABLE SPEED MEASUREMENTS
    # ==================================================

    motor_speed = pd.to_numeric(
        result[motor_speed_column],
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    )

    encoder_speed = pd.to_numeric(
        result[encoder_speed_column],
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    )

    if not allow_imputed_speed:

        motor_imputed = result[
            "motor_speed_rpm_imputed_flag"
        ].fillna(True).astype(bool)

        encoder_imputed = result[
            "encoder_rpm_imputed_flag"
        ].fillna(True).astype(bool)

        motor_speed = motor_speed.mask(
            motor_imputed
        )

        encoder_speed = encoder_speed.mask(
            encoder_imputed
        )

    result["regime_motor_speed_rpm"] = motor_speed

    result["regime_encoder_speed_rpm"] = encoder_speed

    # ==================================================
    # 3. ANGULAR VELOCITY
    # ==================================================

    result["motor_angular_velocity_rad_s"] = (
        motor_speed * RPM_TO_RAD_S
    )

    result["encoder_angular_velocity_rad_s"] = (
        encoder_speed * RPM_TO_RAD_S
    )

    # ==================================================
    # 4. ROTATIONAL DIRECTION
    # ==================================================

    direction_conditions = [
        motor_speed.isna(),

        motor_speed.abs().le(
            stopped_threshold_rpm
        ),

        motor_speed.gt(
            stopped_threshold_rpm
        ),

        motor_speed.lt(
            -stopped_threshold_rpm
        )
    ]

    direction_labels = [
        "unknown",
        "stationary",
        "forward",
        "reverse"
    ]

    result["motor_direction"] = np.select(
        direction_conditions,
        direction_labels,
        default="unknown"
    )

    # ==================================================
    # 5. INITIALIZE DERIVATIVE AND REGIME COLUMNS
    # ==================================================

    result["motor_speed_gradient_rpm_s"] = np.nan

    result[
        "motor_speed_magnitude_gradient_rpm_s"
    ] = np.nan

    result[
        "encoder_speed_gradient_rpm_s"
    ] = np.nan

    result[
        "motor_angular_acceleration_rad_s2"
    ] = np.nan

    result[
        "encoder_angular_acceleration_rad_s2"
    ] = np.nan

    result["operating_regime"] = "unknown"

    result["startup_event_flag"] = False
    result["shutdown_event_flag"] = False
    result["reversal_event_flag"] = False

    result["regime_transition_flag"] = False

    result["regime_elapsed_seconds"] = np.nan

    result["regime_episode_id"] = pd.Series(
        pd.NA,
        index=result.index,
        dtype="string"
    )

    # ==================================================
    # 6. PROCESS EACH ACQUISITION SEGMENT
    # ==================================================

    for segment_id, group in result.groupby(
        segment_column,
        sort=False
    ):

        indices = timestamps.loc[
            group.index
        ].sort_values(
            kind="stable"
        ).index

        group = result.loc[indices]

        time = timestamps.loc[indices]

        speed = motor_speed.loc[indices]

        encoder = encoder_speed.loc[indices]

        dt = time.diff().dt.total_seconds()

        continuous = pd.Series(
            np.isclose(
                dt.to_numpy(dtype=float),
                sampling_interval_seconds,
                rtol=0,
                atol=1e-6
            ),
            index=indices
        )

        # ----------------------------------------------
        # 6.1 Backward derivatives
        # ----------------------------------------------

        motor_gradient = (
            speed.diff() / dt
        ).where(continuous)

        magnitude_gradient = (
            speed.abs().diff() / dt
        ).where(continuous)

        encoder_gradient = (
            encoder.diff() / dt
        ).where(continuous)

        result.loc[
            indices,
            "motor_speed_gradient_rpm_s"
        ] = motor_gradient

        result.loc[
            indices,
            "motor_speed_magnitude_gradient_rpm_s"
        ] = magnitude_gradient

        result.loc[
            indices,
            "encoder_speed_gradient_rpm_s"
        ] = encoder_gradient

        result.loc[
            indices,
            "motor_angular_acceleration_rad_s2"
        ] = motor_gradient * RPM_TO_RAD_S

        result.loc[
            indices,
            "encoder_angular_acceleration_rad_s2"
        ] = encoder_gradient * RPM_TO_RAD_S

        # ----------------------------------------------
        # 6.2 Motor movement states
        # ----------------------------------------------

        known = speed.notna()

        stopped = (
            known
            & speed.abs().le(stopped_threshold_rpm)
        )

        running = (
            known
            & speed.abs().gt(stopped_threshold_rpm)
        )

        previous_stopped = stopped.shift(
            1, fill_value=False
        )

        previous_running = running.shift(
            1, fill_value=False
        )

        startup = (
            continuous
            & previous_stopped
            & running
        )

        shutdown = (
            continuous
            & previous_running
            & stopped
        )

        reversal = (
            continuous
            & running
            & previous_running
            & np.sign(speed).ne(
                np.sign(speed.shift(1))
            )
        )

        result.loc[
            indices,
            "startup_event_flag"
        ] = startup

        result.loc[
            indices,
            "shutdown_event_flag"
        ] = shutdown

        result.loc[
            indices,
            "reversal_event_flag"
        ] = reversal

        # ----------------------------------------------
        # 6.3 Base operating regimes
        # ----------------------------------------------

        regime = np.full(
            len(group),
            "unknown",
            dtype=object
        )

        regime[stopped.to_numpy()] = "stopped"

        steady = (
            running
            & magnitude_gradient.notna()
            & magnitude_gradient.lt(
                acceleration_threshold_rpm_s
            )
            & magnitude_gradient.gt(
                deceleration_threshold_rpm_s
            )
        )

        accelerating = (
            running
            & magnitude_gradient.ge(
                acceleration_threshold_rpm_s
            )
        )

        decelerating = (
            running
            & magnitude_gradient.le(
                deceleration_threshold_rpm_s
            )
        )

        regime[
            steady.to_numpy()
        ] = "steady_state"

        regime[
            accelerating.to_numpy()
        ] = "acceleration"

        regime[
            decelerating.to_numpy()
        ] = "deceleration"

        # ----------------------------------------------
        # 6.4 Startup duration and event priority
        # ----------------------------------------------

        startup_array = startup.to_numpy()
        shutdown_array = shutdown.to_numpy()
        reversal_array = reversal.to_numpy()

        running_array = running.to_numpy()
        continuous_array = continuous.to_numpy()

        time_seconds = (
            time - time.iloc[0]
        ).dt.total_seconds().to_numpy()

        last_startup_time = None

        for i in range(len(group)):

            # Do not carry startup context across
            # missing observations or discontinuities.

            if (
                not continuous_array[i]
                or not running_array[i]
            ):
                last_startup_time = None

            if reversal_array[i]:

                regime[i] = "reversal"
                last_startup_time = None

                continue

            if shutdown_array[i]:

                regime[i] = "shutdown"
                last_startup_time = None

                continue

            if startup_array[i]:

                last_startup_time = time_seconds[i]

                regime[i] = "startup"

                continue

            if last_startup_time is not None:

                elapsed = (
                    time_seconds[i]
                    - last_startup_time
                )

                if elapsed < startup_duration_seconds:

                    regime[i] = "startup"

                else:

                    last_startup_time = None

        regime_series = pd.Series(
            regime,
            index=indices
        )

        result.loc[
            indices,
            "operating_regime"
        ] = regime_series

        # ----------------------------------------------
        # 6.5 Regime transitions and episodes
        # ----------------------------------------------

        previous_regime = regime_series.shift(1)

        transition = (
            continuous
            & regime_series.ne(previous_regime)
            & regime_series.ne("unknown")
            & previous_regime.notna()
            & previous_regime.ne("unknown")
        )

        episode_start = (
            regime_series.ne(previous_regime)
            | ~continuous
        )

        episode_number = (
            episode_start.cumsum().astype(int)
        )

        episode_start_time = time.groupby(
            episode_number
        ).transform("min")

        elapsed = (
            time - episode_start_time
        ).dt.total_seconds()

        episode_id = (
            str(segment_id)
            + "_R"
            + episode_number.astype(str).str.zfill(5)
        )

        known_regime = regime_series.ne("unknown")

        result.loc[
            indices,
            "regime_transition_flag"
        ] = transition

        result.loc[
            indices,
            "regime_elapsed_seconds"
        ] = elapsed.where(known_regime)

        result.loc[
            indices,
            "regime_episode_id"
        ] = episode_id.where(known_regime)

    # ==================================================
    # 7. PRODUCT PRESENCE CONTEXT
    # ==================================================

    result["product_presence"] = (
        "vision_unavailable"
    )

    vision_columns = [
        "vision_available",
        "vision_detection_count"
    ]

    if all(
        column in result.columns
        for column in vision_columns
    ):

        available = result[
            "vision_available"
        ].fillna(False).astype(bool)

        count = pd.to_numeric(
            result["vision_detection_count"],
            errors="coerce"
        )

        result.loc[
            available & count.eq(0),
            "product_presence"
        ] = "no_product_detected"

        result.loc[
            available & count.gt(0),
            "product_presence"
        ] = "product_detected"

    # ==================================================
    # 8. ADDITIONAL QUALITY INDICATORS
    # ==================================================

    result["operating_regime_available"] = (
        result["operating_regime"].ne("unknown")
    )

    result["motor_running_flag"] = (
        motor_speed.abs().gt(
            stopped_threshold_rpm
        ).astype("boolean").mask(
            motor_speed.isna()
        )
    )

    result["steady_state_flag"] = (
        result["operating_regime"]
        .eq("steady_state")
    )

    result["transient_operation_flag"] = (
        result["operating_regime"].isin([
            "startup",
            "acceleration",
            "deceleration",
            "shutdown",
            "reversal"
        ])
    )

    # ==================================================
    # 9. INTEGRITY CHECK
    # ==================================================

    if len(result) != len(df):
        raise RuntimeError(
            "Operating condition processing "
            "changed the number of rows."
        )

    return result


# ======================================================
# 10. OPERATING REGIME SUMMARY
# ======================================================

def summarize_operating_conditions(
    df,
    sampling_interval_seconds=1.0
):

    if "operating_regime" not in df.columns:
        raise KeyError(
            "Operating regimes have not been generated."
        )

    summary = (
        df.groupby(
            "operating_regime",
            dropna=False
        )
        .agg(
            observations=(
                "operating_regime",
                "size"
            ),
            episodes=(
                "regime_episode_id",
                "nunique"
            ),
            mean_motor_speed_rpm=(
                "regime_motor_speed_rpm",
                "mean"
            ),
            median_motor_speed_rpm=(
                "regime_motor_speed_rpm",
                "median"
            ),
            mean_angular_acceleration=(
                "motor_angular_acceleration_rad_s2",
                "mean"
            )
        )
        .reset_index()
    )

    summary["percentage"] = (
        100 * summary["observations"] / len(df)
    )

    summary["represented_duration_seconds"] = (
        summary["observations"]
        * sampling_interval_seconds
    )

    summary["represented_duration_hours"] = (
        summary["represented_duration_seconds"]
        / 3600.0
    )

    return summary.sort_values(
        "observations",
        ascending=False
    ).reset_index(drop=True)