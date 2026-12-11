
"""
Thermal and environmental feature engineering.

PIM_CovRet predictive maintenance framework.

Causal mode:
    Uses valid measured sensor values only.

Offline mode:
    Allows reconstructed environmental measurements.

Psychrometric features are approximate and assume
that temperature and humidity represent the same
local air environment.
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


ENVIRONMENT_FEATURE_COLUMNS = [
    # Measured environmental variables
    "env_feat_internal_temperature_c",
    "env_feat_external_temperature_c",
    "env_feat_vibration_temperature_c",
    "env_feat_internal_humidity_pct",
    "env_feat_external_humidity_pct",

    # Ambient-compensated temperatures
    "env_feat_internal_temperature_rise_c",
    "env_feat_vibration_temperature_rise_c",
    "env_feat_internal_sensor_difference_c",

    # Temperature derivatives
    "env_feat_internal_temperature_rate_c_s",
    "env_feat_external_temperature_rate_c_s",
    "env_feat_vibration_temperature_rate_c_s",
    "env_feat_internal_rise_rate_c_s",
    "env_feat_vibration_rise_rate_c_s",

    # Humidity differences and derivatives
    "env_feat_humidity_difference_pct",
    "env_feat_internal_humidity_rate_pct_s",
    "env_feat_external_humidity_rate_pct_s",

    # Psychrometric features
    "env_feat_internal_dew_point_c",
    "env_feat_external_dew_point_c",
    "env_feat_internal_absolute_humidity_g_m3",
    "env_feat_external_absolute_humidity_g_m3",
    "env_feat_absolute_humidity_difference_g_m3",
    "env_feat_internal_dew_point_depression_c",
    "env_feat_external_dew_point_depression_c"
]


ENVIRONMENT_QUALITY_COLUMNS = [
    "env_feat_temperature_available_flag",
    "env_feat_humidity_available_flag",
    "env_feat_all_inputs_available_flag",
    "env_feat_temperature_imputed_flag",
    "env_feat_humidity_imputed_flag",
    "env_feat_input_imputed_flag",
    "env_feat_uses_offline_reconstruction",
    "env_feat_availability",
    "env_feat_mode"
]


def finite_numeric(series):

    return pd.to_numeric(
        series,
        errors="coerce"
    ).astype(float).replace(
        [np.inf, -np.inf],
        np.nan
    )


def calculate_psychrometric_features(
    temperature_c,
    humidity_pct,
    minimum_temperature_c=0.0,
    maximum_temperature_c=50.0
):
    """
    Calculate approximate dew point, absolute
    humidity and dew point depression.

    The default temperature range restricts the
    approximation to ordinary laboratory conditions.

    Invalid inputs produce missing outputs.
    """

    if not temperature_c.index.equals(
        humidity_pct.index
    ):
        raise ValueError(
            "Temperature and humidity indices differ."
        )

    if (
        not np.isfinite(minimum_temperature_c)
        or not np.isfinite(maximum_temperature_c)
        or minimum_temperature_c < 0
        or maximum_temperature_c > 50
        or minimum_temperature_c >= maximum_temperature_c
    ):
        raise ValueError(
            "Invalid psychrometric temperature range."
        )

    temperature = finite_numeric(
        temperature_c
    )

    humidity = finite_numeric(
        humidity_pct
    )

    valid = (
        temperature.between(
            minimum_temperature_c,
            maximum_temperature_c
        )
        & humidity.gt(0)
        & humidity.le(100)
    )

    temperature = temperature.where(valid)

    humidity = humidity.where(valid)

    # Magnus approximation
    a = 17.62
    b = 243.12

    gamma = (
        np.log(humidity / 100.0)
        + a * temperature / (b + temperature)
    )

    dew_point = (
        b * gamma / (a - gamma)
    )

    saturation_pressure = (
        6.112
        * np.exp(
            a * temperature
            / (b + temperature)
        )
    )

    vapour_pressure = (
        humidity / 100.0
        * saturation_pressure
    )

    absolute_humidity = (
        216.7 * vapour_pressure
        / (temperature + 273.15)
    )

    dew_point_depression = (
        temperature - dew_point
    )

    return pd.DataFrame({
        "dew_point_c": dew_point,
        "absolute_humidity_g_m3": absolute_humidity,
        "dew_point_depression_c": dew_point_depression
    }, index=temperature_c.index)


def generate_environment_features(
    df,
    mode="causal",
    internal_temperature_column="temperature_internal_c",
    external_temperature_column="temperature_external_c",
    vibration_temperature_column="temperature_vibration_sensor_c",
    internal_humidity_column="humidity_internal_pct",
    external_humidity_column="humidity_external_pct",
    timestamp_column="timestamp",
    segment_column="segment_id",
    sampling_interval_seconds=1.0,
    minimum_psychrometric_temperature_c=0.0,
    maximum_psychrometric_temperature_c=50.0
):

    if mode not in ("causal", "offline"):
        raise ValueError(
            f"Unsupported feature mode: {mode}"
        )

    if (
        not np.isfinite(sampling_interval_seconds)
        or sampling_interval_seconds <= 0
    ):
        raise ValueError(
            "Sampling interval must be positive."
        )

    timestamps = validate_temporal_input(
        df,
        timestamp_column,
        segment_column
    )

    temperature_columns = [
        internal_temperature_column,
        external_temperature_column,
        vibration_temperature_column
    ]

    humidity_columns = [
        internal_humidity_column,
        external_humidity_column
    ]

    sensor_columns = (
        temperature_columns + humidity_columns
    )

    require_columns(df, sensor_columns)

    new_columns = (
        ENVIRONMENT_FEATURE_COLUMNS
        + ENVIRONMENT_QUALITY_COLUMNS
    )

    collisions = [
        column for column in new_columns
        if column in df.columns
    ]

    if collisions:
        raise ValueError(
            f"Environmental features already exist: "
            f"{collisions}"
        )

    result = df.copy()

    # --------------------------------------------------
    # 1. Select environmental measurements
    # --------------------------------------------------

    values = {}

    for column in sensor_columns:

        values[column] = finite_numeric(
            get_sensor_values(
                df,
                column,
                mode
            )
        )

    # Humidity validity constraints
    for column in humidity_columns:

        humidity = values[column]

        values[column] = humidity.where(
            humidity.gt(0)
            & humidity.le(100)
        )

    t_internal = values[
        internal_temperature_column
    ]

    t_external = values[
        external_temperature_column
    ]

    t_vibration = values[
        vibration_temperature_column
    ]

    rh_internal = values[
        internal_humidity_column
    ]

    rh_external = values[
        external_humidity_column
    ]

    result[
        "env_feat_internal_temperature_c"
    ] = t_internal

    result[
        "env_feat_external_temperature_c"
    ] = t_external

    result[
        "env_feat_vibration_temperature_c"
    ] = t_vibration

    result[
        "env_feat_internal_humidity_pct"
    ] = rh_internal

    result[
        "env_feat_external_humidity_pct"
    ] = rh_external

    # --------------------------------------------------
    # 2. Ambient-compensated thermal features
    # --------------------------------------------------

    internal_rise = (
        t_internal - t_external
    )

    vibration_rise = (
        t_vibration - t_external
    )

    result[
        "env_feat_internal_temperature_rise_c"
    ] = internal_rise

    result[
        "env_feat_vibration_temperature_rise_c"
    ] = vibration_rise

    result[
        "env_feat_internal_sensor_difference_c"
    ] = (
        t_internal - t_vibration
    )

    # --------------------------------------------------
    # 3. Temporal features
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

    result[
        "env_feat_internal_temperature_rate_c_s"
    ] = derivative(t_internal)

    result[
        "env_feat_external_temperature_rate_c_s"
    ] = derivative(t_external)

    result[
        "env_feat_vibration_temperature_rate_c_s"
    ] = derivative(t_vibration)

    result[
        "env_feat_internal_rise_rate_c_s"
    ] = derivative(internal_rise)

    result[
        "env_feat_vibration_rise_rate_c_s"
    ] = derivative(vibration_rise)

    # --------------------------------------------------
    # 4. Humidity features
    # --------------------------------------------------

    result[
        "env_feat_humidity_difference_pct"
    ] = (
        rh_internal - rh_external
    )

    result[
        "env_feat_internal_humidity_rate_pct_s"
    ] = derivative(rh_internal)

    result[
        "env_feat_external_humidity_rate_pct_s"
    ] = derivative(rh_external)

    # --------------------------------------------------
    # 5. Psychrometric features
    # --------------------------------------------------

    internal_psychrometric = (
        calculate_psychrometric_features(
            t_internal,
            rh_internal,
            minimum_temperature_c=(
                minimum_psychrometric_temperature_c
            ),
            maximum_temperature_c=(
                maximum_psychrometric_temperature_c
            )
        )
    )

    external_psychrometric = (
        calculate_psychrometric_features(
            t_external,
            rh_external,
            minimum_temperature_c=(
                minimum_psychrometric_temperature_c
            ),
            maximum_temperature_c=(
                maximum_psychrometric_temperature_c
            )
        )
    )

    result[
        "env_feat_internal_dew_point_c"
    ] = internal_psychrometric[
        "dew_point_c"
    ]

    result[
        "env_feat_external_dew_point_c"
    ] = external_psychrometric[
        "dew_point_c"
    ]

    result[
        "env_feat_internal_absolute_humidity_g_m3"
    ] = internal_psychrometric[
        "absolute_humidity_g_m3"
    ]

    result[
        "env_feat_external_absolute_humidity_g_m3"
    ] = external_psychrometric[
        "absolute_humidity_g_m3"
    ]

    result[
        "env_feat_absolute_humidity_difference_g_m3"
    ] = (
        internal_psychrometric[
            "absolute_humidity_g_m3"
        ]
        - external_psychrometric[
            "absolute_humidity_g_m3"
        ]
    )

    result[
        "env_feat_internal_dew_point_depression_c"
    ] = internal_psychrometric[
        "dew_point_depression_c"
    ]

    result[
        "env_feat_external_dew_point_depression_c"
    ] = external_psychrometric[
        "dew_point_depression_c"
    ]

    # --------------------------------------------------
    # 6. Measurement availability
    # --------------------------------------------------

    temperature_available = (
        t_internal.notna()
        & t_external.notna()
        & t_vibration.notna()
    )

    humidity_available = (
        rh_internal.notna()
        & rh_external.notna()
    )

    result[
        "env_feat_temperature_available_flag"
    ] = temperature_available

    result[
        "env_feat_humidity_available_flag"
    ] = humidity_available

    result[
        "env_feat_all_inputs_available_flag"
    ] = (
        temperature_available
        & humidity_available
    )

    # --------------------------------------------------
    # 7. Reconstruction provenance
    # --------------------------------------------------

    temperature_imputed = pd.Series(
        False,
        index=df.index,
        dtype=bool
    )

    humidity_imputed = pd.Series(
        False,
        index=df.index,
        dtype=bool
    )

    if mode == "offline":

        for column in sensor_columns:

            flag_column = (
                f"{column}_imputed_flag"
            )

            require_columns(
                df,
                [flag_column]
            )

            if df[flag_column].isna().any():
                raise ValueError(
                    f"Missing imputation flags: "
                    f"{flag_column}"
                )

            flag = (
                df[flag_column].astype(bool)
                & values[column].notna()
            )

            if column in temperature_columns:

                temperature_imputed |= flag

            else:

                humidity_imputed |= flag

    input_imputed = (
        temperature_imputed
        | humidity_imputed
    )

    result[
        "env_feat_temperature_imputed_flag"
    ] = temperature_imputed

    result[
        "env_feat_humidity_imputed_flag"
    ] = humidity_imputed

    result[
        "env_feat_input_imputed_flag"
    ] = input_imputed

    # A backward derivative may depend on the
    # previous reconstructed observation.

    work = pd.DataFrame({
        "segment": df[segment_column],
        "timestamp": timestamps,
        "imputed": input_imputed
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

    previous_imputed = grouped[
        "imputed"
    ].shift(
        1,
        fill_value=False
    )

    # Conservative row-level dependency flag.
    dependency = (
        work["imputed"]
        | (
            previous_imputed
            & consecutive
        )
    )

    result[
        "env_feat_uses_offline_reconstruction"
    ] = dependency.reindex(df.index)

    # --------------------------------------------------
    # 8. Feature availability
    # --------------------------------------------------

    result[
        "env_feat_availability"
    ] = calculate_feature_availability(
        result,
        ENVIRONMENT_FEATURE_COLUMNS
    )

    result["env_feat_mode"] = mode

    # --------------------------------------------------
    # 9. Integrity validation
    # --------------------------------------------------

    validate_feature_output(
        original=df,
        featured=result,
        feature_columns=new_columns
    )

    return result


def summarize_environment_features(df):

    require_columns(
        df,
        ENVIRONMENT_FEATURE_COLUMNS
    )

    records = []

    for column in ENVIRONMENT_FEATURE_COLUMNS:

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
            "maximum": valid.max(),
            "unique_values": valid.nunique(),

            "zero_observations": int(
                valid.eq(0).sum()
            )
        })

    return pd.DataFrame(records)