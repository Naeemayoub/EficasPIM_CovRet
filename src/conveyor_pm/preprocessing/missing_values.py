
"""
Segment-aware missing-value treatment for PIM_CovRet.

No partial interpolation of long missing runs.
No interpolation across acquisition segments.
Original sensor columns are preserved.
"""

import numpy as np
import pandas as pd


def interpolate_short_gaps(
    series,
    maximum_gap_bins=2,
    eligible_mask=None,
    operating_state=None
):
    """
    Reconstruct complete short internal missing runs.

    Parameters
    ----------
    series : pandas.Series
        Numerical observations on a regular grid.

    maximum_gap_bins : int
        Maximum permitted missing-run length.

    eligible_mask : pandas.Series or None
        True where reconstruction is permitted.

    operating_state : pandas.Series or None
        If supplied, both endpoints must have
        the same known operating state.

    Returns
    -------
    corrected : pandas.Series
    imputed_flag : pandas.Series
    """

    if (
        not isinstance(maximum_gap_bins, int)
        or maximum_gap_bins < 1
    ):
        raise ValueError(
            "maximum_gap_bins must be a positive integer."
        )

    values = pd.to_numeric(
        series,
        errors="coerce"
    ).astype(float)

    values = values.replace(
        [np.inf, -np.inf],
        np.nan
    )

    corrected = values.copy()

    imputed_flag = pd.Series(
        False,
        index=series.index,
        dtype=bool
    )

    if eligible_mask is None:
        eligible = np.ones(
            len(values),
            dtype=bool
        )
    else:
        eligible = (
            eligible_mask.reindex(series.index)
            .fillna(False)
            .to_numpy(dtype=bool)
        )

    missing = values.isna().to_numpy()

    if not missing.any():
        return corrected, imputed_flag

    # Identify complete consecutive missing runs.
    padded = np.r_[False, missing, False]

    changes = np.diff(
        padded.astype(np.int8)
    )

    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)

    data = values.to_numpy(copy=True)

    for start, end in zip(starts, ends):

        gap_length = end - start

        # Never partially fill a long missing run.
        if gap_length > maximum_gap_bins:
            continue

        # Never extrapolate at segment boundaries.
        if start == 0 or end == len(data):
            continue

        # The complete run must be eligible.
        if not eligible[start:end].all():
            continue

        left = data[start - 1]
        right = data[end]

        if not (
            np.isfinite(left)
            and np.isfinite(right)
        ):
            continue

        # Prevent interpolation across different
        # known operating states.
        if operating_state is not None:

            left_state = operating_state.iloc[start - 1]
            right_state = operating_state.iloc[end]

            if (
                pd.isna(left_state)
                or pd.isna(right_state)
                or left_state == "unknown"
                or right_state == "unknown"
                or left_state != right_state
            ):
                continue

        interpolated = np.linspace(
            left,
            right,
            gap_length + 2
        )[1:-1]

        corrected.iloc[start:end] = interpolated

        imputed_flag.iloc[start:end] = True

    return corrected, imputed_flag


def process_missing_values(
    df,
    columns,
    maximum_gap_bins=2,
    segment_column="segment_id",
    timestamp_column="timestamp",
    prevent_state_transitions=True
):
    """
    Apply short-gap reconstruction independently
    within every acquisition segment.

    Creates corrected columns and imputation flags.
    """

    required = [
        segment_column,
        timestamp_column,
        "empty_bin_flag"
    ]

    missing_columns = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing_columns:
        raise KeyError(
            f"Missing required columns: {missing_columns}"
        )

    result = df.copy()

    result[timestamp_column] = pd.to_datetime(
        result[timestamp_column],
        utc=True,
        errors="raise"
    )

    if result[segment_column].isna().any():
        raise ValueError("Missing segment identifiers.")

    if result[timestamp_column].isna().any():
        raise ValueError("Missing timestamps.")

    result = result.sort_values(
        [segment_column, timestamp_column],
        kind="stable"
    ).reset_index(drop=True)

    if result.duplicated(
        [segment_column, timestamp_column]
    ).any():
        raise ValueError("Duplicate temporal grid keys.")

    # Confirm the expected one-second grid.
    intervals = result.groupby(
        segment_column
    )[timestamp_column].diff().dropna()

    if not intervals.eq(
        pd.Timedelta(seconds=1)
    ).all():
        raise ValueError(
            "Input must contain a regular one-second grid."
        )

    if (
        prevent_state_transitions
        and "operating_state" not in result.columns
    ):
        raise KeyError("operating_state is required.")

    for column in columns:

        if column not in result.columns:
            raise KeyError(
                f"Sensor column not found: {column}"
            )

        valid_column = f"{column}_valid"

        # Prefer the quality-filtered representation.
        source_column = (
            valid_column
            if valid_column in result.columns
            else column
        )

        corrected_column = f"{column}_corrected"
        flag_column = f"{column}_imputed_flag"

        result[corrected_column] = (
            result[source_column].astype(float)
        )

        result[flag_column] = False

        for _, group in result.groupby(
            segment_column,
            sort=False
        ):

            state = None

            if prevent_state_transitions:
                state = group["operating_state"]

            corrected, imputed = interpolate_short_gaps(
                series=group[source_column],
                maximum_gap_bins=maximum_gap_bins,
                eligible_mask=group["empty_bin_flag"],
                operating_state=state
            )

            result.loc[
                group.index,
                corrected_column
            ] = corrected

            result.loc[
                group.index,
                flag_column
            ] = imputed

    if len(result) != len(df):
        raise RuntimeError(
            "Missing-value processing changed row count."
        )

    return result