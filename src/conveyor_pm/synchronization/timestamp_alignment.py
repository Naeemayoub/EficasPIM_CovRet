
"""
Timestamp alignment module for PIM_CovRet.

Responsibilities:
    1. Validate timestamp and segment information.
    2. Normalize timestamps to UTC.
    3. Preserve original acquisition timestamps.
    4. Assign observations to regular time bins.
    5. Construct independent segment-wise time grids.
    6. Calculate temporal alignment statistics.

No interpolation, aggregation or hardware clock
correction is performed in this module.
"""

import numpy as np
import pandas as pd


def get_sampling_frequency(
    sampling_interval_seconds=1.0
):
    """
    Convert the configured sampling interval
    into a pandas Timedelta.
    """

    interval = float(sampling_interval_seconds)

    if not np.isfinite(interval) or interval <= 0:

        raise ValueError(
            "Sampling interval must be finite "
            "and greater than zero."
        )

    frequency = pd.to_timedelta(
        interval,
        unit="s"
    )

    if frequency <= pd.Timedelta(0):

        raise ValueError(
            "Sampling interval is too small."
        )

    return frequency


def validate_alignment_input(
    df,
    timestamp_column="timestamp",
    segment_column="segment_id"
):
    """
    Validate the input dataset before alignment.
    """

    if not isinstance(df, pd.DataFrame):

        raise TypeError(
            "Alignment input must be a DataFrame."
        )

    if df.empty:

        raise ValueError(
            "Alignment input dataset is empty."
        )

    required_columns = [
        timestamp_column,
        segment_column
    ]

    missing_columns = [

        column

        for column in required_columns

        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing alignment columns: "
            f"{missing_columns}"
        )

    if df[segment_column].isna().any():

        raise ValueError(
            "Missing acquisition segment identifiers."
        )

    timestamps = df[timestamp_column]

    if not isinstance(
        timestamps.dtype,
        pd.DatetimeTZDtype
    ):

        raise TypeError(
            "Input timestamps must be timezone-aware. "
            "Use the validated ingestion dataset."
        )

    if timestamps.isna().any():

        raise ValueError(
            "Invalid timestamps found in "
            "the alignment input."
        )

    return True


def align_timestamps(
    df,
    sampling_interval_seconds=1.0,
    timestamp_column="timestamp",
    segment_column="segment_id"
):
    """
    Assign each observation to a regular time bin.

    The original timestamp is preserved.

    Returns
    -------
    pandas.DataFrame
        Original observations with additional
        temporal alignment columns.
    """

    validate_alignment_input(
        df,
        timestamp_column=timestamp_column,
        segment_column=segment_column
    )

    frequency = get_sampling_frequency(
        sampling_interval_seconds
    )

    aligned = df.copy()

    # Normalize timezone without changing
    # the physical acquisition time.
    aligned[timestamp_column] = (
        aligned[timestamp_column]
        .dt.tz_convert("UTC")
    )

    # Preserve the original timestamp.
    aligned["original_timestamp"] = (
        aligned[timestamp_column].copy()
    )

    # Assign observations to left-closed bins.
    aligned["aligned_timestamp"] = (
        aligned[timestamp_column]
        .dt.floor(frequency)
    )

    # Time at which the complete bin is available.
    aligned["bin_end_timestamp"] = (
        aligned["aligned_timestamp"]
        + frequency
    )

    # Calculate the position of each observation
    # within its assigned time bin.
    aligned["alignment_offset_s"] = (

        aligned["original_timestamp"]

        - aligned["aligned_timestamp"]

    ).dt.total_seconds()

    aligned["alignment_offset_ms"] = (
        aligned["alignment_offset_s"] * 1000
    )

    # Preserve temporal ordering within segments.
    aligned = aligned.sort_values(

        [
            segment_column,
            "original_timestamp"
        ],

        kind="stable"

    ).reset_index(drop=True)

    # Count observations assigned to each bin.
    aligned["bin_observation_count"] = (

        aligned.groupby(

            [
                segment_column,
                "aligned_timestamp"
            ],

            sort=False

        )[timestamp_column]

        .transform("size")
    )

    aligned["multiple_observations_flag"] = (
        aligned["bin_observation_count"] > 1
    )

    # Verify that no observations were lost.
    if len(aligned) != len(df):

        raise RuntimeError(
            "Timestamp alignment changed "
            "the number of observations."
        )

    interval_seconds = (
        frequency.total_seconds()
    )

    valid_offsets = (

        aligned["alignment_offset_s"].ge(0)

        & aligned["alignment_offset_s"].lt(
            interval_seconds
        )
    )

    if not valid_offsets.all():

        raise RuntimeError(
            "Invalid timestamp alignment offsets."
        )

    return aligned


def create_segment_time_grid(
    segment_df,
    sampling_interval_seconds=1.0,
    segment_column="segment_id"
):
    """
    Construct a complete regular time grid for
    one acquisition segment.

    Missing bins are retained.
    """

    if segment_df.empty:

        raise ValueError(
            "Cannot construct a grid for "
            "an empty segment."
        )

    required_columns = [
        segment_column,
        "aligned_timestamp"
    ]

    for column in required_columns:

        if column not in segment_df.columns:

            raise KeyError(
                f"Required column missing: {column}"
            )

    if segment_df[segment_column].isna().any():

        raise ValueError(
            "Missing segment identifier."
        )

    if segment_df[segment_column].nunique() != 1:

        raise ValueError(
            "Grid construction requires exactly "
            "one acquisition segment."
        )

    frequency = get_sampling_frequency(
        sampling_interval_seconds
    )

    timestamps = segment_df["aligned_timestamp"]

    if timestamps.isna().any():

        raise ValueError(
            "Missing aligned timestamps."
        )

    if not timestamps.eq(
        timestamps.dt.floor(frequency)
    ).all():

        raise ValueError(
            "Timestamps do not match "
            "the configured sampling grid."
        )

    segment_id = segment_df[
        segment_column
    ].iloc[0]

    start_time = timestamps.min()

    end_time = timestamps.max()

    regular_timestamps = pd.date_range(

        start=start_time,

        end=end_time,

        freq=frequency
    )

    grid = pd.DataFrame({

        segment_column: segment_id,

        "aligned_timestamp":
            regular_timestamps
    })

    grid["bin_end_timestamp"] = (
        grid["aligned_timestamp"]
        + frequency
    )

    grid["grid_index"] = np.arange(
        len(grid)
    )

    grid["grid_elapsed_s"] = (

        grid["aligned_timestamp"]

        - start_time

    ).dt.total_seconds()

    # Number of source observations in each bin.
    observation_counts = (

        segment_df.groupby(
            "aligned_timestamp"
        )

        .size()

        .reindex(
            regular_timestamps,
            fill_value=0
        )
    )

    grid["source_observation_count"] = (
        observation_counts.to_numpy(
            dtype=np.int64
        )
    )

    grid["empty_bin_flag"] = (
        grid["source_observation_count"].eq(0)
    )

    grid["multiple_observations_flag"] = (
        grid["source_observation_count"].gt(1)
    )

    grid["observed_bin_flag"] = (
        grid["source_observation_count"].gt(0)
    )

    # Identify bins whose boundaries extend
    # outside the observed recording span.
    if "original_timestamp" in segment_df.columns:

        first_observation = (
            segment_df["original_timestamp"].min()
        )

        last_observation = (
            segment_df["original_timestamp"].max()
        )

        grid["boundary_bin_flag"] = (

            grid["aligned_timestamp"].lt(
                first_observation
            )

            | grid["bin_end_timestamp"].gt(
                last_observation
            )
        )

    # Verify observation conservation.
    if (
        grid["source_observation_count"].sum()
        != len(segment_df)
    ):

        raise RuntimeError(
            "Time-grid observation conservation failed."
        )

    return grid


def build_regular_time_grid(
    aligned_df,
    sampling_interval_seconds=1.0,
    segment_column="segment_id"
):
    """
    Construct regular time grids independently
    for all acquisition segments.

    No grid is created across acquisition
    interruptions or segment boundaries.
    """

    if aligned_df.empty:

        raise ValueError(
            "Cannot construct a grid "
            "from an empty dataset."
        )

    if segment_column not in aligned_df.columns:

        raise KeyError(
            f"Missing segment column: "
            f"{segment_column}"
        )

    if aligned_df[segment_column].isna().any():

        raise ValueError(
            "Missing segment identifiers."
        )

    grids = []

    for segment_id, segment_df in (
        aligned_df.groupby(
            segment_column,
            sort=False
        )
    ):

        segment_grid = create_segment_time_grid(

            segment_df,

            sampling_interval_seconds=(
                sampling_interval_seconds
            ),

            segment_column=segment_column
        )

        grids.append(segment_grid)

    combined_grid = pd.concat(
        grids,
        ignore_index=True
    )

    combined_grid = combined_grid.sort_values(

        [
            "aligned_timestamp",
            segment_column
        ],

        kind="stable"

    ).reset_index(drop=True)

    # Each segment must have one row per time bin.
    duplicate_bins = combined_grid.duplicated(

        subset=[
            segment_column,
            "aligned_timestamp"
        ]
    )

    if duplicate_bins.any():

        raise RuntimeError(
            "Duplicate segment-time bins detected."
        )

    # Verify that every original observation
    # is represented in the generated grid.
    if (
        combined_grid[
            "source_observation_count"
        ].sum()

        != len(aligned_df)
    ):

        raise RuntimeError(
            "Combined grid observation "
            "conservation failed."
        )

    return combined_grid


def calculate_alignment_statistics(
    aligned_df,
    grid_df,
    segment_column="segment_id"
):
    """
    Generate global timestamp alignment statistics.
    """

    total_observations = len(aligned_df)

    total_bins = len(grid_df)

    empty_bins = int(
        grid_df["empty_bin_flag"].sum()
    )

    observed_bins = int(
        grid_df["observed_bin_flag"].sum()
    )

    multiple_bins = int(
        grid_df[
            "multiple_observations_flag"
        ].sum()
    )

    offsets = aligned_df[
        "alignment_offset_ms"
    ]

    report = {

        "original_observations":
            int(total_observations),

        "total_segments":
            int(
                aligned_df[
                    segment_column
                ].nunique()
            ),

        "total_grid_bins":
            int(total_bins),

        "observed_bins":
            observed_bins,

        "empty_bins":
            empty_bins,

        "multiple_observation_bins":
            multiple_bins,

        "bin_coverage_pct":
            float(
                100 * observed_bins / total_bins
            ) if total_bins else 0.0,

        "empty_bin_pct":
            float(
                100 * empty_bins / total_bins
            ) if total_bins else 0.0,

        "mean_alignment_offset_ms":
            float(offsets.mean()),

        "median_alignment_offset_ms":
            float(offsets.median()),

        "maximum_alignment_offset_ms":
            float(offsets.max()),

        "p95_alignment_offset_ms":
            float(offsets.quantile(0.95)),

        "observation_conservation":
            bool(
                grid_df[
                    "source_observation_count"
                ].sum()

                == total_observations
            )
    }

    return report