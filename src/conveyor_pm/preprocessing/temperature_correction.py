
"""
Conservative temperature reconstruction.

Reconstructs:
    1. Short missing acquisition intervals.
    2. Short intervals containing flagged zero readings.

Preserves:
    1. Original temperature observations.
    2. Long missing intervals.
    3. Original quality flags.
"""

import numpy as np
import pandas as pd

from .missing_values import interpolate_short_gaps


TEMPERATURE_COLUMNS = [
    "temperature_internal_c",
    "temperature_external_c",
    "temperature_vibration_sensor_c"
]


def correct_temperature(
    df,
    columns=None,
    maximum_gap_bins=2,
    segment_column="segment_id",
    timestamp_column="timestamp",
    zero_is_suspect=True
):

    if columns is None:
        columns = TEMPERATURE_COLUMNS

    result = df.copy()

    if not result.index.is_unique:
        raise ValueError(
            "DataFrame index must be unique."
        )

    required = [
        segment_column,
        timestamp_column,
        "empty_bin_flag"
    ]

    for column in columns:
        required.extend([
            column,
            f"{column}_valid"
        ])

    missing = [
        c for c in required
        if c not in result.columns
    ]

    if missing:
        raise KeyError(
            f"Missing temperature columns: {missing}"
        )

    for column in columns:

        valid_column = f"{column}_valid"
        corrected_column = f"{column}_corrected"
        flag_column = f"{column}_imputed_flag"
        zero_column = f"{column}_zero_suspect_flag"
        method_column = f"{column}_imputation_method"

        raw = pd.to_numeric(
            result[column],
            errors="coerce"
        )

        values = pd.to_numeric(
            result[valid_column],
            errors="coerce"
        ).replace(
            [np.inf, -np.inf],
            np.nan
        )

        # Only treat zero readings as suspect when
        # rejected by the upstream quality filter.
        suspect_zero = (
            raw.eq(0)
            & values.isna()
            & zero_is_suspect
        )

        result[zero_column] = suspect_zero

        result[corrected_column] = values
        result[flag_column] = False

        result[method_column] = np.where(
            values.notna(),
            "measured",
            "unresolved"
        )

        for _, group in result.groupby(
            segment_column,
            sort=False
        ):

            group = group.sort_values(
                timestamp_column,
                kind="stable"
            )

            timestamps = pd.to_datetime(
                group[timestamp_column],
                utc=True,
                errors="raise"
            )

            if not timestamps.diff().dropna().eq(
                pd.Timedelta(seconds=1)
            ).all():
                raise ValueError(
                    "Expected regular one-second grid."
                )

            eligible = (
                group["empty_bin_flag"].fillna(False)
                | group[zero_column]
            )

            corrected, imputed = (
                interpolate_short_gaps(
                    series=values.loc[group.index],
                    maximum_gap_bins=maximum_gap_bins,
                    eligible_mask=eligible
                )
            )

            result.loc[
                group.index,
                corrected_column
            ] = corrected

            result.loc[
                group.index,
                flag_column
            ] = imputed

            indices = group.index[
                imputed.to_numpy()
            ]

            result.loc[
                indices,
                method_column
            ] = "offline_short_gap_linear"

    return result