
"""
Shared utilities for physics-informed feature engineering.

PIM_CovRet predictive maintenance framework.

All temporal operations are segment-aware.
No future observations are used by temporal derivatives.
"""

import numpy as np
import pandas as pd


# ======================================================
# 1. REQUIRED COLUMN VALIDATION
# ======================================================

def require_columns(df, columns):

    missing = [
        column
        for column in columns
        if column not in df.columns
    ]

    if missing:
        raise KeyError(
            f"Missing required columns: {missing}"
        )


# ======================================================
# 2. NUMERIC CONVERSION
# ======================================================

def finite_numeric(series):

    return pd.to_numeric(
        series,
        errors="coerce"
    ).astype(float).replace(
        [np.inf, -np.inf],
        np.nan
    )


# ======================================================
# 3. SAFE DIVISION
# ======================================================

def safe_divide(
    numerator,
    denominator,
    minimum_absolute_denominator=1e-12
):

    threshold = float(
        minimum_absolute_denominator
    )

    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError(
            "Denominator threshold must be "
            "finite and positive."
        )

    if not numerator.index.equals(
        denominator.index
    ):
        raise ValueError(
            "Numerator and denominator indexes "
            "must match."
        )

    numerator = finite_numeric(numerator)
    denominator = finite_numeric(denominator)

    eligible = (
        numerator.notna()
        & denominator.notna()
        & denominator.abs().ge(threshold)
    )

    result = pd.Series(
        np.nan,
        index=numerator.index,
        dtype=float
    )

    result.loc[eligible] = (
        numerator.loc[eligible]
        / denominator.loc[eligible]
    )

    return result.replace(
        [np.inf, -np.inf],
        np.nan
    )


# ======================================================
# 4. FEATURE SOURCE SELECTION
# ======================================================

def select_sensor_column(
    df,
    sensor,
    mode="causal"
):

    if mode == "causal":

        column = f"{sensor}_valid"

    elif mode == "offline":

        column = f"{sensor}_corrected"

    else:

        raise ValueError(
            f"Unsupported feature mode: {mode}"
        )

    require_columns(df, [column])

    return column


def get_sensor_values(
    df,
    sensor,
    mode="causal"
):

    column = select_sensor_column(
        df,
        sensor,
        mode
    )

    return finite_numeric(df[column])


# ======================================================
# 5. RPM CONVERSION
# ======================================================

def rpm_to_rad_s(series):

    return (
        finite_numeric(series)
        * 2.0
        * np.pi
        / 60.0
    )


# ======================================================
# 6. TEMPORAL GRID VALIDATION
# ======================================================

def validate_temporal_input(
    df,
    timestamp_column="timestamp",
    segment_column="segment_id"
):

    require_columns(
        df,
        [
            timestamp_column,
            segment_column
        ]
    )

    if df.empty:
        raise ValueError(
            "Feature input cannot be empty."
        )

    if not df.index.is_unique:
        raise ValueError(
            "Feature input index must be unique."
        )

    timestamps = pd.to_datetime(
        df[timestamp_column],
        utc=True,
        errors="raise"
    )

    if timestamps.isna().any():
        raise ValueError(
            "Missing timestamps detected."
        )

    if df[segment_column].isna().any():
        raise ValueError(
            "Missing segment identifiers."
        )

    keys = pd.DataFrame({

        "segment": df[segment_column],

        "timestamp": timestamps

    })

    if keys.duplicated().any():
        raise ValueError(
            "Duplicate segment-timestamp keys."
        )

    return timestamps


# ======================================================
# 7. BACKWARD TEMPORAL DIFFERENCE
# ======================================================

def backward_derivative(
    df,
    values,
    timestamp_column="timestamp",
    segment_column="segment_id",
    sampling_interval_seconds=1.0
):

    interval = float(
        sampling_interval_seconds
    )

    if not np.isfinite(interval) or interval <= 0:
        raise ValueError(
            "Sampling interval must be "
            "finite and positive."
        )

    timestamps = validate_temporal_input(
        df,
        timestamp_column,
        segment_column
    )

    if not values.index.equals(df.index):
        raise ValueError(
            "Values must match the input index."
        )

    work = pd.DataFrame({

        "_timestamp": timestamps,

        "_segment": df[segment_column],

        "_value": finite_numeric(values)

    })

    work = work.sort_values(
        ["_segment", "_timestamp"],
        kind="stable"
    )

    grouped = work.groupby(
        "_segment",
        sort=False,
        observed=True
    )

    previous_value = grouped[
        "_value"
    ].shift(1)

    delta_time = grouped[
        "_timestamp"
    ].diff().dt.total_seconds()

    consecutive = pd.Series(

        np.isclose(
            delta_time.to_numpy(),
            interval,
            rtol=0,
            atol=1e-6
        ),

        index=work.index
    )

    eligible = (

        consecutive

        & work["_value"].notna()

        & previous_value.notna()
    )

    derivative = pd.Series(
        np.nan,
        index=work.index,
        dtype=float
    )

    derivative.loc[eligible] = (

        (
            work.loc[eligible, "_value"]
            - previous_value.loc[eligible]
        )

        / delta_time.loc[eligible]
    )

    return derivative.replace(

        [np.inf, -np.inf],

        np.nan

    ).reindex(df.index)


# ======================================================
# 8. FEATURE AVAILABILITY
# ======================================================

def calculate_feature_availability(
    df,
    columns
):

    if not columns:
        raise ValueError(
            "Feature column list cannot be empty."
        )

    require_columns(df, columns)

    return (
        df[columns]
        .notna()
        .mean(axis=1)
    )


# ======================================================
# 9. FEATURE INTEGRITY VALIDATION
# ======================================================

def validate_feature_output(
    original,
    featured,
    feature_columns
):

    if len(original) != len(featured):
        raise RuntimeError(
            "Feature engineering changed row count."
        )

    if not original.index.equals(
        featured.index
    ):
        raise RuntimeError(
            "Feature engineering changed row indexes."
        )

    require_columns(
        featured,
        list(original.columns)
    )

    pd.testing.assert_frame_equal(

        original,

        featured[original.columns],

        check_exact=True
    )

    require_columns(
        featured,
        feature_columns
    )

    if len(feature_columns) != len(
        set(feature_columns)
    ):
        raise ValueError(
            "Duplicate feature names."
        )

    numeric = featured[
        feature_columns
    ].select_dtypes(
        include="number"
    )

    if not numeric.empty:

        values = numeric.to_numpy(
            dtype=float,
            na_value=np.nan
        )

        if np.isinf(values).any():

            raise RuntimeError(
                "Infinite feature values detected."
            )

    return {

        "row_conservation": True,

        "original_values_preserved": True,

        "feature_count": len(feature_columns),

        "infinite_features": 0
    }