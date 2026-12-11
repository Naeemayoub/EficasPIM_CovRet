
"""
Acquisition segmentation module.

Identifies continuous acquisition periods using
timestamp differences and acquisition dates.
"""

from pathlib import Path

import numpy as np
import pandas as pd


def identify_segments(
    df,
    source_file,
    gap_threshold_seconds=30
):
    """
    Identify continuous acquisition segments.

    Parameters
    ----------
    df : pandas.DataFrame
        Validated time-series measurements.

    source_file : str
        Original experimental data filename.

    gap_threshold_seconds : float
        Maximum allowed time difference before
        starting a new acquisition segment.

    Returns
    -------
    pandas.DataFrame
        Dataset with acquisition segment information.
    """

    df = df.copy()

    # Validate required columns.
    if "timestamp" not in df.columns:

        raise KeyError(
            "Timestamp column is missing."
        )

    if (
        not np.isfinite(gap_threshold_seconds)
        or gap_threshold_seconds <= 0
    ):

        raise ValueError(
            "Gap threshold must be finite and positive."
        )

    # Ensure timestamps are UTC datetime values.
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
        errors="raise"
    )

    if df["timestamp"].isna().any():

        raise ValueError(
            "Invalid timestamps must be removed "
            "before acquisition segmentation."
        )

    # Sort observations chronologically.
    df = df.sort_values(
        "timestamp",
        kind="stable"
    ).reset_index(drop=True)

    # Extract UTC acquisition date.
    df["acquisition_date"] = (
        df["timestamp"]
        .dt.strftime("%Y-%m-%d")
    )

    # Calculate consecutive sampling intervals.
    df["sampling_interval_s"] = (
        df["timestamp"]
        .diff()
        .dt.total_seconds()
    )

    # Identify long acquisition gaps.
    df["acquisition_gap_flag"] = (
        df["sampling_interval_s"].gt(
            gap_threshold_seconds
        )
    )

    # Identify changes in acquisition date.
    date_changed = (
        df["acquisition_date"]
        .ne(df["acquisition_date"].shift())
    )

    # Start a new segment when:
    # 1. It is the first observation.
    # 2. A long acquisition gap occurs.
    # 3. The acquisition date changes.
    df["segment_start"] = (

        df["sampling_interval_s"].isna()

        | df["acquisition_gap_flag"]

        | date_changed
    )

    # Assign sequential segment numbers.
    df["segment_number"] = (
        df["segment_start"]
        .cumsum()
        .astype(int)
    )

    # Extract filename without extension.
    file_id = Path(source_file).stem

    # Generate unique segment identifiers.
    df["segment_id"] = (
        file_id
        + "_S"
        + df["segment_number"]
        .astype(str)
        .str.zfill(3)
    )

    # Calculate elapsed time within each segment.
    segment_start_time = (
        df.groupby("segment_id")[
            "timestamp"
        ].transform("min")
    )

    df["segment_elapsed_s"] = (
        df["timestamp"] - segment_start_time
    ).dt.total_seconds()

    # Sampling interval within each segment.
    # The first observation has no preceding
    # observation in the same segment.
    df["segment_sampling_interval_s"] = (
        df.groupby("segment_id")[
            "timestamp"
        ]
        .diff()
        .dt.total_seconds()
    )

    return df
