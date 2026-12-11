
"""
Humidity reconstruction for PIM_CovRet.

Offline mode:
    Daily median reference reconstruction.

Causal mode:
    Expanding historical median within each segment.

Original measurements are preserved.
"""

import numpy as np
import pandas as pd


def build_daily_humidity_reference(
    df,
    column="humidity_internal_pct_valid",
    date_column="acquisition_date",
    minimum_observations=60,
    maximum_iqr=2.0
):

    records = []

    for date, group in df.groupby(
        date_column,
        sort=True
    ):

        values = pd.to_numeric(
            group[column],
            errors="coerce"
        )

        values = values.where(
            values.gt(0) & values.le(100)
        ).dropna()

        count = len(values)

        median = (
            float(values.median())
            if count else np.nan
        )

        iqr = (
            float(
                values.quantile(0.75)
                - values.quantile(0.25)
            )
            if count else np.nan
        )

        eligible = bool(
            count >= minimum_observations
            and np.isfinite(iqr)
            and iqr <= maximum_iqr
        )

        records.append({
            date_column: date,
            "valid_observations": count,
            "humidity_median_pct": median,
            "humidity_iqr_pct": iqr,
            "reference_eligible": eligible,
            "humidity_reference_pct": (
                median if eligible else np.nan
            )
        })

    return pd.DataFrame(
        records,
        columns=[
            date_column,
            "valid_observations",
            "humidity_median_pct",
            "humidity_iqr_pct",
            "reference_eligible",
            "humidity_reference_pct"
        ]
    )


def correct_humidity(
    df,
    mode="offline",
    minimum_observations=60,
    maximum_iqr=2.0,
    date_column="acquisition_date",
    segment_column="segment_id",
    timestamp_column="timestamp"
):

    if mode not in {"offline", "causal"}:
        raise ValueError(
            "Mode must be offline or causal."
        )

    if minimum_observations < 1:
        raise ValueError(
            "Minimum observations must be positive."
        )

    if maximum_iqr < 0:
        raise ValueError(
            "Maximum IQR cannot be negative."
        )

    raw_column = "humidity_internal_pct"
    valid_column = f"{raw_column}_valid"

    required = [
        raw_column,
        valid_column,
        date_column,
        segment_column,
        timestamp_column
    ]

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        raise KeyError(
            f"Missing humidity columns: {missing}"
        )

    result = df.copy()

    if not result.index.is_unique:
        raise ValueError(
            "DataFrame index must be unique."
        )

    if result[required[2:]].isna().any().any():
        raise ValueError(
            "Missing temporal identifiers."
        )

    values = pd.to_numeric(
        result[valid_column],
        errors="coerce"
    )

    values = values.where(
        values.gt(0) & values.le(100)
    )

    corrected_column = (
        "humidity_internal_pct_corrected"
    )

    reference_column = (
        "humidity_internal_reference_pct"
    )

    flag_column = (
        "humidity_internal_pct_imputed_flag"
    )

    method_column = (
        "humidity_internal_imputation_method"
    )

    result[corrected_column] = values
    result[reference_column] = np.nan
    result[flag_column] = False

    result[method_column] = np.where(
        values.notna(),
        "measured",
        "unresolved"
    )

    reference_table = pd.DataFrame()

    # --------------------------------------------------
    # Offline reconstruction
    # --------------------------------------------------

    if mode == "offline":

        reference_table = (
            build_daily_humidity_reference(
                result,
                column=valid_column,
                date_column=date_column,
                minimum_observations=minimum_observations,
                maximum_iqr=maximum_iqr
            )
        )

        lookup = reference_table.set_index(
            date_column
        )["humidity_reference_pct"]

        result[reference_column] = (
            result[date_column].map(lookup)
        )

        eligible = (
            values.isna()
            & result[reference_column].notna()
        )

        result.loc[
            eligible,
            corrected_column
        ] = result.loc[
            eligible,
            reference_column
        ]

        result.loc[
            eligible,
            flag_column
        ] = True

        result.loc[
            eligible,
            method_column
        ] = "offline_daily_median"

    # --------------------------------------------------
    # Causal reconstruction
    # --------------------------------------------------

    else:

        for _, group in result.groupby(
            [date_column, segment_column],
            sort=False
        ):

            group = group.sort_values(
                timestamp_column,
                kind="stable"
            )

            history = values.loc[group.index]

            # Exclude the current observation.
            past = history.shift(1)

            expanding = past.expanding(
                min_periods=minimum_observations
            )

            median = expanding.median()

            iqr = (
                expanding.quantile(0.75)
                - expanding.quantile(0.25)
            )

            reference = median.where(
                iqr.le(maximum_iqr)
            )

            result.loc[
                group.index,
                reference_column
            ] = reference

            eligible = (
                history.isna()
                & reference.notna()
            )

            indices = group.index[
                eligible.to_numpy()
            ]

            result.loc[
                indices,
                corrected_column
            ] = reference.loc[indices]

            result.loc[
                indices,
                flag_column
            ] = True

            result.loc[
                indices,
                method_column
            ] = "causal_past_median"

    if len(result) != len(df):
        raise RuntimeError(
            "Humidity correction changed row count."
        )

    return result, reference_table