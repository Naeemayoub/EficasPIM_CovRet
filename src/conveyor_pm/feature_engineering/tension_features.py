
"""
Physics-informed belt tension features.

PIM_CovRet predictive maintenance framework.

Raw nonpositive measurements are preserved as
diagnostic information, not treated as verified faults.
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


TENSION_FEATURE_COLUMNS = [
    "tension_feat_value_n",
    "tension_feat_rate_n_s",
    "tension_feat_second_derivative_n_s2",
    "tension_feat_absolute_rate_n_s",
    "tension_feat_raw_nonpositive_flag",
    "tension_feat_near_zero_positive_flag",
    "tension_feat_intermediate_positive_flag",
    "tension_feat_elevated_positive_flag",
    "tension_feat_regime_transition_flag"
]


TENSION_CALIBRATED_COLUMNS = [
    "tension_feat_normalized",
    "tension_feat_deviation_n",
    "tension_feat_relative_deviation"
]


TENSION_QUALITY_COLUMNS = [
    "tension_feat_raw_regime",
    "tension_feat_regime",
    "tension_feat_input_available_flag",
    "tension_feat_input_imputed_flag",
    "tension_feat_uses_offline_reconstruction",
    "tension_feat_availability",
    "tension_feat_mode"
]


def classify_regime(
    values,
    near_zero_threshold_n,
    elevated_threshold_n
):

    values = pd.to_numeric(
        values,
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    )

    regime = pd.Series(
        "unavailable",
        index=values.index,
        dtype="string"
    )

    regime.loc[
        values.le(0)
    ] = "nonpositive"

    regime.loc[
        values.gt(0)
        & values.lt(near_zero_threshold_n)
    ] = "near_zero_positive"

    regime.loc[
        values.ge(near_zero_threshold_n)
        & values.lt(elevated_threshold_n)
    ] = "intermediate_positive"

    regime.loc[
        values.ge(elevated_threshold_n)
    ] = "elevated_positive"

    return regime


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


def generate_tension_features(
    df,
    mode="causal",
    tension_column="belt_tension_n",
    timestamp_column="timestamp",
    segment_column="segment_id",
    sampling_interval_seconds=1.0,
    near_zero_threshold_n=0.1,
    elevated_threshold_n=1.5,
    reference_tension_n=None
):

    if mode not in ("causal", "offline"):
        raise ValueError(
            f"Unsupported mode: {mode}"
        )

    parameters = [
        sampling_interval_seconds,
        near_zero_threshold_n,
        elevated_threshold_n
    ]

    if not all(
        np.isfinite(x) and x > 0
        for x in parameters
    ):
        raise ValueError(
            "Thresholds and sampling interval "
            "must be finite and positive."
        )

    if elevated_threshold_n <= near_zero_threshold_n:
        raise ValueError(
            "Elevated threshold must exceed "
            "near-zero threshold."
        )

    if reference_tension_n is not None:

        reference_tension_n = float(
            reference_tension_n
        )

        if (
            not np.isfinite(reference_tension_n)
            or reference_tension_n <= 0
        ):
            raise ValueError(
                "Reference tension must be "
                "finite and positive."
            )

    timestamps = validate_temporal_input(
        df,
        timestamp_column,
        segment_column
    )

    require_columns(
        df,
        [tension_column]
    )

    new_columns = (
        TENSION_FEATURE_COLUMNS
        + TENSION_CALIBRATED_COLUMNS
        + TENSION_QUALITY_COLUMNS
    )

    collisions = [
        c for c in new_columns
        if c in df.columns
    ]

    if collisions:
        raise ValueError(
            f"Tension features already exist: "
            f"{collisions}"
        )

    result = df.copy()

    # --------------------------------------------------
    # 1. Raw and selected tension measurements
    # --------------------------------------------------

    raw = pd.to_numeric(
        df[tension_column],
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    )

    tension = get_sensor_values(
        df,
        tension_column,
        mode
    )

    # Positive-candidate tension only.
    # Raw nonpositive measurements remain preserved.

    tension = tension.where(
        tension.gt(0)
    )

    available = tension.notna()

    raw_regime = classify_regime(
        raw,
        near_zero_threshold_n,
        elevated_threshold_n
    )

    regime = classify_regime(
        tension,
        near_zero_threshold_n,
        elevated_threshold_n
    )

    result["tension_feat_value_n"] = tension

    result[
        "tension_feat_raw_regime"
    ] = raw_regime

    result[
        "tension_feat_regime"
    ] = regime

    # --------------------------------------------------
    # 2. Temporal tension features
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

    rate = derivative(tension)

    result["tension_feat_rate_n_s"] = rate

    result[
        "tension_feat_second_derivative_n_s2"
    ] = derivative(rate)

    result[
        "tension_feat_absolute_rate_n_s"
    ] = rate.abs()

    # --------------------------------------------------
    # 3. Measurement-regime indicators
    # --------------------------------------------------

    result[
        "tension_feat_raw_nonpositive_flag"
    ] = nullable_indicator(
        raw.le(0),
        raw.notna()
    )

    result[
        "tension_feat_near_zero_positive_flag"
    ] = nullable_indicator(
        regime.eq("near_zero_positive"),
        available
    )

    result[
        "tension_feat_intermediate_positive_flag"
    ] = nullable_indicator(
        regime.eq("intermediate_positive"),
        available
    )

    result[
        "tension_feat_elevated_positive_flag"
    ] = nullable_indicator(
        regime.eq("elevated_positive"),
        available
    )

    # --------------------------------------------------
    # 4. Reconstruction provenance
    # --------------------------------------------------

    imputed = pd.Series(
        False,
        index=df.index,
        dtype=bool
    )

    if mode == "offline":

        flag_column = (
            f"{tension_column}_imputed_flag"
        )

        require_columns(df, [flag_column])

        if df[flag_column].isna().any():
            raise ValueError(
                "Missing tension imputation flags."
            )

        imputed = df[flag_column].astype(bool)

    # --------------------------------------------------
    # 5. Segment-aware temporal context
    # --------------------------------------------------

    work = pd.DataFrame({
        "segment": df[segment_column],
        "timestamp": timestamps,
        "regime": regime,
        "imputed": imputed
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

    previous_regime = grouped[
        "regime"
    ].shift(1)

    transition_available = (
        consecutive
        & work["regime"].ne("unavailable")
        & previous_regime.notna()
        & previous_regime.ne("unavailable")
    ).fillna(False)

    transition = nullable_indicator(
        work["regime"].ne(
            previous_regime
        ).fillna(False),
        transition_available
    )

    result[
        "tension_feat_regime_transition_flag"
    ] = transition.reindex(df.index)

    # Conservative provenance for features
    # requiring up to three consecutive inputs.

    previous_imputed = grouped[
        "imputed"
    ].shift(
        1,
        fill_value=False
    )

    previous_two_imputed = grouped[
        "imputed"
    ].shift(
        2,
        fill_value=False
    )

    previous_consecutive = (
        consecutive.groupby(
            work["segment"],
            observed=True
        ).shift(
            1,
            fill_value=False
        )
    )

    dependency = (
        work["imputed"]
        | (
            previous_imputed
            & consecutive
        )
        | (
            previous_two_imputed
            & consecutive
            & previous_consecutive
        )
    )

    # --------------------------------------------------
    # 6. Optional calibrated features
    # --------------------------------------------------

    for column in TENSION_CALIBRATED_COLUMNS:
        result[column] = np.nan

    if reference_tension_n is not None:

        deviation = (
            tension - reference_tension_n
        )

        result[
            "tension_feat_normalized"
        ] = (
            tension / reference_tension_n
        )

        result[
            "tension_feat_deviation_n"
        ] = deviation

        result[
            "tension_feat_relative_deviation"
        ] = (
            deviation / reference_tension_n
        )

    # --------------------------------------------------
    # 7. Quality and availability
    # --------------------------------------------------

    result[
        "tension_feat_input_available_flag"
    ] = available

    result[
        "tension_feat_input_imputed_flag"
    ] = imputed

    result[
        "tension_feat_uses_offline_reconstruction"
    ] = dependency.reindex(df.index)

    active_columns = list(
        TENSION_FEATURE_COLUMNS
    )

    if reference_tension_n is not None:
        active_columns.extend(
            TENSION_CALIBRATED_COLUMNS
        )

    result[
        "tension_feat_availability"
    ] = calculate_feature_availability(
        result,
        active_columns
    )

    result["tension_feat_mode"] = mode

    # --------------------------------------------------
    # 8. Integrity checks
    # --------------------------------------------------

    validate_feature_output(
        original=df,
        featured=result,
        feature_columns=new_columns
    )

    return result


def summarize_tension_features(df):

    columns = (
        TENSION_FEATURE_COLUMNS
        + TENSION_CALIBRATED_COLUMNS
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
                if len(df) else np.nan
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