
"""
Belt tension reconstruction and descriptive regimes.

No replacement of measured low tension with normal tension.
No automatic fault labelling.
No normalization using the complete dataset.
"""

import numpy as np
import pandas as pd

from .missing_values import process_missing_values


def classify_tension_regime(
    series,
    near_zero_threshold_n=0.1,
    elevated_threshold_n=1.5
):

    if not (
        0 < near_zero_threshold_n
        < elevated_threshold_n
    ):
        raise ValueError(
            "Invalid tension regime thresholds."
        )

    values = pd.to_numeric(
        series,
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    )

    conditions = [

        values.isna(),

        values.le(0),

        values.gt(0)
        & values.le(near_zero_threshold_n),

        values.gt(near_zero_threshold_n)
        & values.lt(elevated_threshold_n),

        values.ge(elevated_threshold_n)
    ]

    labels = [
        "missing",
        "nonpositive",
        "near_zero_positive",
        "intermediate_positive",
        "elevated_positive"
    ]

    return pd.Series(
        np.select(
            conditions,
            labels,
            default="unknown"
        ),
        index=series.index
    )


def correct_tension(
    df,
    maximum_gap_bins=2,
    segment_column="segment_id",
    timestamp_column="timestamp",
    near_zero_threshold_n=0.1,
    elevated_threshold_n=1.5,
    reference_value_n=None
):

    required = [
        "belt_tension_n",
        "belt_tension_n_valid",
        "operating_state",
        "empty_bin_flag",
        segment_column,
        timestamp_column
    ]

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        raise KeyError(
            f"Missing tension columns: {missing}"
        )

    result = df.copy()

    # --------------------------------------------------
    # 1. Preserve raw tension regimes
    # --------------------------------------------------

    result["tension_raw_regime"] = (
        classify_tension_regime(
            result["belt_tension_n"],
            near_zero_threshold_n,
            elevated_threshold_n
        )
    )

    # --------------------------------------------------
    # 2. Reconstruct short acquisition gaps
    # --------------------------------------------------

    result = process_missing_values(
        df=result,
        columns=["belt_tension_n"],
        maximum_gap_bins=maximum_gap_bins,
        segment_column=segment_column,
        timestamp_column=timestamp_column,
        prevent_state_transitions=True
    )

    corrected_column = (
        "belt_tension_n_corrected"
    )

    flag_column = (
        "belt_tension_n_imputed_flag"
    )

    # --------------------------------------------------
    # 3. Reject interpolation between different
    #    descriptive tension regimes
    # --------------------------------------------------

    for _, group in result.groupby(
        segment_column,
        sort=False
    ):

        imputed = group[
            flag_column
        ].to_numpy(dtype=bool)

        padded = np.r_[False, imputed, False]

        changes = np.diff(
            padded.astype(np.int8)
        )

        starts = np.flatnonzero(changes == 1)
        ends = np.flatnonzero(changes == -1)

        endpoint_regimes = classify_tension_regime(
            group["belt_tension_n_valid"],
            near_zero_threshold_n,
            elevated_threshold_n
        )

        for start, end in zip(starts, ends):

            if start == 0 or end == len(group):
                reject = True

            else:
                left = endpoint_regimes.iloc[start - 1]
                right = endpoint_regimes.iloc[end]

                reject = (
                    left != right
                    or left in {
                        "missing",
                        "nonpositive",
                        "unknown"
                    }
                )

            if reject:

                indices = group.index[start:end]

                result.loc[
                    indices,
                    corrected_column
                ] = np.nan

                result.loc[
                    indices,
                    flag_column
                ] = False

    # --------------------------------------------------
    # 4. Corrected tension regime
    # --------------------------------------------------

    result["tension_corrected_regime"] = (
        classify_tension_regime(
            result[corrected_column],
            near_zero_threshold_n,
            elevated_threshold_n
        )
    )

    result["tension_near_zero_positive_flag"] = (
        result["tension_raw_regime"]
        .eq("near_zero_positive")
    )

    result["tension_raw_nonpositive_flag"] = (
        result["tension_raw_regime"]
        .eq("nonpositive")
    )

    # --------------------------------------------------
    # 5. Optional externally supplied reference
    # --------------------------------------------------

    result["belt_tension_reference_n"] = np.nan
    result["belt_tension_normalized"] = np.nan
    result["belt_tension_relative_deviation"] = np.nan

    if reference_value_n is not None:

        reference = float(reference_value_n)

        if (
            not np.isfinite(reference)
            or reference <= 0
        ):
            raise ValueError(
                "Reference tension must be finite "
                "and positive."
            )

        result["belt_tension_reference_n"] = (
            reference
        )

        result["belt_tension_normalized"] = (
            result[corrected_column] / reference
        )

        result[
            "belt_tension_relative_deviation"
        ] = (
            result[corrected_column] - reference
        ) / reference

    if len(result) != len(df):
        raise RuntimeError(
            "Tension correction changed row count."
        )

    return result