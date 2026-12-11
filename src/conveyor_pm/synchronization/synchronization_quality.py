
"""
Synchronization quality reporting for PIM_CovRet.
"""

import pandas as pd


def generate_synchronization_report(
    synchronized_df,
    sensor_columns,
    segment_column="segment_id"
):
    """
    Generate JSON-compatible synchronization
    quality statistics.
    """

    df = synchronized_df

    total_bins = len(df)

    observed_bins = int(
        df["observed_bin_flag"].sum()
    )

    empty_bins = int(
        df["empty_bin_flag"].sum()
    )

    source_observations = int(
        df["source_observation_count"].sum()
    )

    report = {

        "total_grid_bins":
            int(total_bins),

        "source_observations":
            source_observations,

        "total_columns":
            int(len(df.columns)),

        "total_segments":
            int(df[segment_column].nunique()),

        "observed_bins":
            observed_bins,

        "empty_bins":
            empty_bins,

        "multiple_observation_bins":
            int(
                df[
                    "multiple_observations_flag"
                ].sum()
            ),

        "temporal_coverage_pct":
            float(
                100 * observed_bins / total_bins
            ) if total_bins else 0.0,

        "empty_bin_pct":
            float(
                100 * empty_bins / total_bins
            ) if total_bins else 0.0,

        "sensor_quality": {},

        "vision_quality": {},

        "operating_conditions": {}
    }

    # --------------------------------------------------
    # Sensor-specific availability.
    # --------------------------------------------------

    for column in sensor_columns:

        if column not in df.columns:

            continue

        raw_available = int(
            df[column].notna().sum()
        )

        valid_column = f"{column}_valid"

        valid_available = int(
            df[valid_column].notna().sum()
        )

        report["sensor_quality"][column] = {

            "raw_available_bins":
                raw_available,

            "raw_missing_bins":
                int(total_bins - raw_available),

            "valid_available_bins":
                valid_available,

            "valid_missing_bins":
                int(total_bins - valid_available),

            "raw_coverage_pct":
                float(
                    100 * raw_available / total_bins
                ) if total_bins else 0.0,

            "valid_coverage_pct":
                float(
                    100 * valid_available / total_bins
                ) if total_bins else 0.0,

            "suspect_source_observations":
                int(
                    df[
                        f"{column}_suspect_count"
                    ].sum()
                )
        }

    # --------------------------------------------------
    # Computer vision availability.
    # --------------------------------------------------

    if "vision_available" in df.columns:

        available = int(
            df["vision_available"].sum()
        )

        report["vision_quality"] = {

            "available_bins":
                available,

            "unavailable_bins":
                int(total_bins - available),

            "missing_vision_in_observed_bins":
                int(
                    df["vision_missing_flag"].sum()
                ),

            "available_pct":
                float(
                    100 * available / total_bins
                ) if total_bins else 0.0,

            "bins_with_detections":
                int(
                    df[
                        "vision_detection_count"
                    ].gt(0).sum()
                ),

            "valid_empty_detection_bins":
                int(
                    df[
                        "vision_detection_count"
                    ].eq(0).sum()
                ),

            "selected_detection_count_sum":
                int(
                    df[
                        "vision_detection_count"
                    ].sum()
                )
        }

    # --------------------------------------------------
    # Motor operating conditions.
    # --------------------------------------------------

    if "operating_state" in df.columns:

        report["operating_conditions"] = {

            str(state): int(count)

            for state, count in df[
                "operating_state"
            ].value_counts().items()
        }

    return report


def generate_segment_summary(
    synchronized_df,
    segment_column="segment_id"
):
    """
    Generate per-segment temporal coverage report.
    """

    summary = (

        synchronized_df.groupby(
            segment_column
        ).agg(

            start_time=(
                "timestamp", "min"
            ),

            end_time=(
                "timestamp", "max"
            ),

            total_bins=(
                "timestamp", "size"
            ),

            source_observations=(
                "source_observation_count", "sum"
            ),

            observed_bins=(
                "observed_bin_flag", "sum"
            ),

            empty_bins=(
                "empty_bin_flag", "sum"
            ),

            multiple_observation_bins=(
                "multiple_observations_flag", "sum"
            )
        )

        .reset_index()
    )

    summary["coverage_pct"] = (

        100

        * summary["observed_bins"]

        / summary["total_bins"]
    )

    return summary


def generate_empty_gap_summary(
    synchronized_df,
    segment_column="segment_id"
):
    """
    Identify consecutive empty-bin runs.

    No gaps are joined across segments.
    """

    records = []

    for segment_id, group in (

        synchronized_df.groupby(
            segment_column,
            sort=False
        )
    ):

        group = group.sort_values(
            "timestamp"
        ).copy()

        empty = group[
            "empty_bin_flag"
        ]

        run_id = (

            empty.ne(empty.shift())

            .cumsum()
        )

        empty_rows = group.loc[
            empty
        ]

        for _, gap in empty_rows.groupby(

            run_id.loc[empty]

        ):

            records.append({

                segment_column:
                    segment_id,

                "gap_start":
                    gap["timestamp"].iloc[0],

                "gap_end_exclusive":
                    gap["bin_end_timestamp"].iloc[-1],

                "missing_bins":
                    int(len(gap)),

                "gap_duration_seconds":
                    float(

                        (

                            gap[
                                "bin_end_timestamp"
                            ].iloc[-1]

                            - gap[
                                "timestamp"
                            ].iloc[0]

                        ).total_seconds()
                    )
            })

    return pd.DataFrame(

        records,

        columns=[

            segment_column,

            "gap_start",

            "gap_end_exclusive",

            "missing_bins",

            "gap_duration_seconds"
        ]
    )