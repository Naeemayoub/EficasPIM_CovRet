
"""
Data quality reporting for PIM_CovRet.

Generates JSON-compatible statistics for:
    - Missing values
    - Numerical sensor measurements
    - Sensor quality flags
    - Acquisition timing
    - Acquisition segmentation
    - Computer vision measurements
    - Motor operating conditions
"""

import numpy as np
import pandas as pd


def safe_float(value):

    if pd.isna(value):
        return None

    value = float(value)

    if not np.isfinite(value):
        return None

    return value


def generate_quality_report(df):

    total_rows = len(df)

    report = {
        "total_rows": int(total_rows),
        "total_columns": int(len(df.columns)),
        "columns": df.columns.tolist(),
        "missing_values": {},
        "numeric_statistics": {},
        "quality_flags": {},
        "acquisition": {},
        "vision": {},
        "operating_conditions": {}
    }

    # ==================================================
    # 1. MISSING VALUES
    # ==================================================

    for column in df.columns:

        missing_count = int(
            df[column].isna().sum()
        )

        missing_percentage = (
            100.0 * missing_count / total_rows
            if total_rows > 0
            else 0.0
        )

        report["missing_values"][column] = {

            "count": missing_count,

            "percentage": round(
                missing_percentage, 6
            )
        }

    # ==================================================
    # 2. NUMERICAL SENSOR STATISTICS
    # ==================================================

    numeric_columns = df.select_dtypes(
        include=[np.number]
    ).columns

    for column in numeric_columns:

        values = df[column].replace(
            [np.inf, -np.inf],
            np.nan
        ).dropna()

        report["numeric_statistics"][column] = {

            "valid_count": int(len(values)),

            "minimum": safe_float(values.min()),

            "maximum": safe_float(values.max()),

            "mean": safe_float(values.mean()),

            "median": safe_float(values.median()),

            "std": safe_float(values.std()),

            "zero_count": int(
                values.eq(0).sum()
            ),

            "negative_count": int(
                values.lt(0).sum()
            )
        }

    # ==================================================
    # 3. DATA QUALITY FLAGS
    # ==================================================

    flag_columns = [

        column

        for column in df.columns

        if column.endswith("_flag")
        or column.endswith("_parse_error")
    ]

    for column in flag_columns:

        flag_count = int(
            df[column].eq(True).sum()
        )

        report["quality_flags"][column] = {

            "count": flag_count,

            "percentage": round(
                100.0 * flag_count / total_rows,
                6
            ) if total_rows else 0.0
        }

    # ==================================================
    # 4. ACQUISITION TIMING
    # ==================================================

    acquisition = report["acquisition"]

    if "timestamp" in df.columns:

        timestamps = pd.to_datetime(
            df["timestamp"],
            utc=True,
            errors="coerce"
        ).dropna()

        acquisition["start_timestamp"] = (
            timestamps.min().isoformat()
            if not timestamps.empty
            else None
        )

        acquisition["end_timestamp"] = (
            timestamps.max().isoformat()
            if not timestamps.empty
            else None
        )

        acquisition["duplicate_timestamp_rows"] = int(
            timestamps.duplicated(
                keep=False
            ).sum()
        )

    if "sampling_interval_s" in df.columns:

        intervals = df[
            "sampling_interval_s"
        ].dropna()

        acquisition["median_interval_s"] = (
            safe_float(intervals.median())
        )

        acquisition["maximum_interval_s"] = (
            safe_float(intervals.max())
        )

        acquisition["minimum_interval_s"] = (
            safe_float(intervals.min())
        )

        acquisition["mean_interval_s"] = (
            safe_float(intervals.mean())
        )

        acquisition["std_interval_s"] = (
            safe_float(intervals.std())
        )

    if "segment_sampling_interval_s" in df.columns:

        intervals = df[
            "segment_sampling_interval_s"
        ].dropna()

        acquisition["within_segment_median_s"] = (
            safe_float(intervals.median())
        )

        acquisition["within_segment_maximum_s"] = (
            safe_float(intervals.max())
        )

    # ==================================================
    # 5. ACQUISITION SEGMENTS
    # ==================================================

    if "segment_id" in df.columns:

        acquisition["segments"] = int(
            df["segment_id"].nunique()
        )

        segment_sizes = df.groupby(
            "segment_id"
        ).size()

        acquisition["segment_sizes"] = {

            str(segment_id): int(size)

            for segment_id, size
            in segment_sizes.items()
        }

        if "timestamp" in df.columns:

            segment_times = df.groupby(
                "segment_id"
            )["timestamp"].agg(
                ["min", "max"]
            )

            durations = (
                segment_times["max"]
                - segment_times["min"]
            ).dt.total_seconds()

            acquisition["total_segment_duration_s"] = (
                safe_float(durations.sum())
            )

    if "acquisition_gap_flag" in df.columns:

        acquisition["long_gap_count"] = int(
            df["acquisition_gap_flag"].sum()
        )

    # ==================================================
    # 6. COMPUTER VISION STATISTICS
    # ==================================================

    vision = report["vision"]

    if "vision_available" in df.columns:

        vision["available_rows"] = int(
            df["vision_available"].eq(True).sum()
        )

        vision["unavailable_rows"] = int(
            df["vision_available"].eq(False).sum()
        )

    if "vision_missing_flag" in df.columns:

        vision["missing_rows"] = int(
            df["vision_missing_flag"].sum()
        )

    if "vision_parse_error" in df.columns:

        vision["parse_error_rows"] = int(
            df["vision_parse_error"].sum()
        )

    if "vision_detection_count" in df.columns:

        counts = df["vision_detection_count"]

        vision["total_detections"] = int(
            counts.sum()
        )

        vision["rows_with_detections"] = int(
            counts.gt(0).sum()
        )

        vision["empty_detection_rows"] = int(
            counts.eq(0).sum()
        )

        vision["missing_detection_rows"] = int(
            counts.isna().sum()
        )

    class_columns = {
        "WhiteBox": "vision_WhiteBox_count",
        "GreenBox": "vision_GreenBox_count",
        "RedBox": "vision_RedBox_count",
        "Other": "vision_other_count"
    }

    vision["class_detection_counts"] = {}

    for class_name, column in class_columns.items():

        if column in df.columns:

            vision["class_detection_counts"][
                class_name
            ] = int(df[column].sum())

    # ==================================================
    # 7. MOTOR OPERATING CONDITIONS
    # ==================================================

    if "operating_state" in df.columns:

        state_counts = df[
            "operating_state"
        ].value_counts(dropna=False)

        report["operating_conditions"] = {

            str(state): int(count)

            for state, count
            in state_counts.items()
        }

    return report