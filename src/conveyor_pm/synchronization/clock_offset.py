
"""
Clock correction module for PIM_CovRet.

Supports externally calibrated:
    - Fixed timestamp offset correction.
    - Linear clock drift correction.

Positive correction values move timestamps forward.
Negative correction values move timestamps backward.

No automatic clock calibration is performed.
"""

import numpy as np
import pandas as pd


def apply_clock_correction(
    df,
    timestamp_column="timestamp",
    offset_seconds=0.0,
    drift_ppm=0.0,
    reference_timestamp=None
):
    """
    Apply a known clock correction.

    Parameters
    ----------
    df : pandas.DataFrame

    timestamp_column : str
        Original timestamp column.

    offset_seconds : float
        Signed additive correction in seconds.

    drift_ppm : float
        Signed additive drift correction in ppm.

    reference_timestamp : datetime-like
        Calibration reference time.

        Required for nonzero drift correction.

    Returns
    -------
    pandas.DataFrame
        Dataset with corrected timestamps and
        clock correction metadata.
    """

    if timestamp_column not in df.columns:

        raise KeyError(
            f"Missing timestamp column: "
            f"{timestamp_column}"
        )

    offset_seconds = float(offset_seconds)

    drift_ppm = float(drift_ppm)

    if not np.isfinite(offset_seconds):

        raise ValueError(
            "Clock offset must be finite."
        )

    if not np.isfinite(drift_ppm):

        raise ValueError(
            "Clock drift must be finite."
        )

    corrected = df.copy()

    timestamps = corrected[timestamp_column]

    if not isinstance(
        timestamps.dtype,
        pd.DatetimeTZDtype
    ):

        raise TypeError(
            "Clock correction requires "
            "timezone-aware timestamps."
        )

    timestamps = timestamps.dt.tz_convert(
        "UTC"
    )

    if timestamps.isna().any():

        raise ValueError(
            "Invalid timestamps found during "
            "clock correction."
        )

    corrected["timestamp_before_clock_correction"] = (
        timestamps.copy()
    )

    if drift_ppm != 0.0:

        if reference_timestamp is None:

            raise ValueError(
                "Nonzero drift correction requires "
                "a calibration reference timestamp."
            )

        reference = pd.Timestamp(
            reference_timestamp
        )

        if pd.isna(reference):

            raise ValueError(
                "Invalid calibration reference timestamp."
            )

        if reference.tzinfo is None:

            raise ValueError(
                "Calibration reference timestamp "
                "must be timezone-aware."
            )

        reference = reference.tz_convert(
            "UTC"
        )

        elapsed_seconds = (

            timestamps - reference

        ).dt.total_seconds()

        drift_seconds = (

            elapsed_seconds

            * drift_ppm

            * 1e-6
        )

    else:

        drift_seconds = pd.Series(

            0.0,

            index=corrected.index,

            dtype=float
        )

    corrected["clock_offset_s"] = (
        offset_seconds
    )

    corrected["clock_drift_ppm"] = (
        drift_ppm
    )

    corrected["clock_drift_correction_s"] = (
        drift_seconds
    )

    corrected["total_clock_correction_s"] = (

        offset_seconds

        + drift_seconds
    )

    corrected[timestamp_column] = (

        timestamps

        + pd.to_timedelta(

            corrected[
                "total_clock_correction_s"
            ],

            unit="s"
        )
    )

    corrected["clock_correction_applied"] = (

        corrected[
            "total_clock_correction_s"
        ].ne(0)
    )

    return corrected


def calculate_clock_correction_statistics(df):
    """
    Summarize applied clock corrections.
    """

    required_columns = [
        "total_clock_correction_s",
        "clock_correction_applied"
    ]

    for column in required_columns:

        if column not in df.columns:

            raise KeyError(
                f"Missing correction column: "
                f"{column}"
            )

    corrections = df[
        "total_clock_correction_s"
    ]

    return {

        "total_observations":
            int(len(df)),

        "corrected_observations":
            int(
                df[
                    "clock_correction_applied"
                ].sum()
            ),

        "mean_correction_s":
            float(corrections.mean())
            if len(df) else None,

        "maximum_absolute_correction_s":
            float(corrections.abs().max())
            if len(df) else None
    }