
"""
Preprocessing quality verification.

PIM_CovRet predictive maintenance framework.

Validates data integrity and generates reproducible
preprocessing quality reports.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd


# ======================================================
# 1. DATA INTEGRITY VALIDATION
# ======================================================

def validate_preprocessing_integrity(
    original,
    processed,
    segment_column="segment_id",
    timestamp_column="timestamp",
    sampling_interval_seconds=1.0,
    preserve_original_columns=True
):

    keys = [
        segment_column,
        timestamp_column
    ]

    for name, df in [
        ("original", original),
        ("processed", processed)
    ]:

        missing = [
            c for c in keys
            if c not in df.columns
        ]

        if missing:
            raise KeyError(
                f"{name}: missing columns {missing}"
            )

        if df[keys].isna().any().any():
            raise ValueError(
                f"{name}: missing grid identifiers."
            )

        if df.duplicated(keys).any():
            raise ValueError(
                f"{name}: duplicate grid identifiers."
            )

    if len(original) != len(processed):
        raise RuntimeError(
            "Preprocessing changed the number of rows."
        )

    original_sorted = (
        original.sort_values(keys)
        .reset_index(drop=True)
    )

    processed_sorted = (
        processed.sort_values(keys)
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        original_sorted[keys],
        processed_sorted[keys]
    )

    original_segments = (
        original[segment_column].nunique()
    )

    processed_segments = (
        processed[segment_column].nunique()
    )

    if original_segments != processed_segments:
        raise RuntimeError(
            "Acquisition segments were changed."
        )

    missing_columns = [
        c for c in original.columns
        if c not in processed.columns
    ]

    if missing_columns:
        raise RuntimeError(
            f"Original columns removed: "
            f"{missing_columns}"
        )

    if preserve_original_columns:

        pd.testing.assert_frame_equal(
            original_sorted,
            processed_sorted[
                original_sorted.columns
            ],
            check_exact=True
        )

    timestamps = pd.to_datetime(
        processed_sorted[timestamp_column],
        utc=True,
        errors="raise"
    )

    intervals = timestamps.groupby(
        processed_sorted[segment_column]
    ).diff().dt.total_seconds()

    valid_intervals = intervals.dropna()

    regular_grid = bool(
        np.isclose(
            valid_intervals,
            sampling_interval_seconds,
            rtol=0,
            atol=1e-6
        ).all()
    )

    if not regular_grid:
        raise RuntimeError(
            "Irregular synchronized grid detected."
        )

    return {

        "original_rows": int(len(original)),

        "processed_rows": int(len(processed)),

        "row_conservation": True,

        "original_segments": int(
            original_segments
        ),

        "processed_segments": int(
            processed_segments
        ),

        "segment_conservation": True,

        "grid_key_conservation": True,

        "duplicate_grid_keys": 0,

        "regular_time_grid": regular_grid,

        "original_columns": int(
            len(original.columns)
        ),

        "processed_columns": int(
            len(processed.columns)
        ),

        "new_columns": [
            c for c in processed.columns
            if c not in original.columns
        ],

        "original_values_preserved": (
            True
            if preserve_original_columns
            else None
        )
    }


# ======================================================
# 2. NUMERIC SENSOR QUALITY SUMMARY
# ======================================================

def generate_sensor_quality_summary(
    df,
    sensor_columns
):

    if df.empty:
        raise ValueError(
            "Cannot summarize an empty dataset."
        )

    records = []

    for sensor in sensor_columns:

        if sensor not in df.columns:
            raise KeyError(
                f"Missing sensor column: {sensor}"
            )

        raw = pd.to_numeric(
            df[sensor],
            errors="coerce"
        ).replace(
            [np.inf, -np.inf],
            np.nan
        )

        valid_column = f"{sensor}_valid"

        corrected_column = (
            f"{sensor}_corrected"
        )

        imputed_column = (
            f"{sensor}_imputed_flag"
        )

        if valid_column in df.columns:

            valid = pd.to_numeric(
                df[valid_column],
                errors="coerce"
            ).replace(
                [np.inf, -np.inf],
                np.nan
            )

        else:

            valid = raw.copy()

        if corrected_column in df.columns:

            corrected = pd.to_numeric(
                df[corrected_column],
                errors="coerce"
            ).replace(
                [np.inf, -np.inf],
                np.nan
            )

            correction_available = True

        else:

            corrected = valid.copy()

            correction_available = False

        reconstructed = (
            valid.isna()
            & corrected.notna()
        )

        modified_valid = (
            valid.notna()
            & (
                corrected.isna()
                | corrected.ne(valid)
            )
        )

        if imputed_column in df.columns:

            imputed = (
                df[imputed_column]
                .fillna(False)
                .astype(bool)
            )

            imputed_count = int(
                imputed.sum()
            )

            unflagged_reconstructed = int(
                (reconstructed & ~imputed).sum()
            )

            flagged_but_missing = int(
                (imputed & corrected.isna()).sum()
            )

            flagged_existing_valid = int(
                (imputed & valid.notna()).sum()
            )

        else:

            imputed_count = None

            unflagged_reconstructed = int(
                reconstructed.sum()
            )

            flagged_but_missing = None

            flagged_existing_valid = None

        records.append({

            "sensor": sensor,

            "total_bins": len(df),

            "correction_available": (
                correction_available
            ),

            "raw_available_bins": int(
                raw.notna().sum()
            ),

            "valid_measured_bins": int(
                valid.notna().sum()
            ),

            "corrected_available_bins": int(
                corrected.notna().sum()
            ),

            "reconstructed_bins": int(
                reconstructed.sum()
            ),

            "imputed_flag_bins": imputed_count,

            "remaining_missing_bins": int(
                corrected.isna().sum()
            ),

            "modified_valid_bins": int(
                modified_valid.sum()
            ),

            "unflagged_reconstructed_bins": (
                unflagged_reconstructed
            ),

            "flagged_but_missing_bins": (
                flagged_but_missing
            ),

            "flagged_existing_valid_bins": (
                flagged_existing_valid
            ),

            "raw_coverage_pct": (
                100 * raw.notna().mean()
            ),

            "valid_coverage_pct": (
                100 * valid.notna().mean()
            ),

            "corrected_coverage_pct": (
                100 * corrected.notna().mean()
            ),

            "coverage_gain_percentage_points": (
                100 * (
                    corrected.notna().mean()
                    - valid.notna().mean()
                )
            ),

            "corrected_mean": corrected.mean(),

            "corrected_median": corrected.median(),

            "corrected_std": corrected.std(),

            "corrected_min": corrected.min(),

            "corrected_max": corrected.max()
        })

    return pd.DataFrame(records)


# ======================================================
# 3. DAILY QUALITY SUMMARY
# ======================================================

def generate_daily_quality_summary(
    df,
    sensor_columns,
    timestamp_column="timestamp"
):

    dates = pd.to_datetime(
        df[timestamp_column],
        utc=True,
        errors="raise"
    ).dt.strftime("%Y-%m-%d")

    records = []

    for date, group in df.groupby(
        dates,
        sort=True
    ):

        summary = generate_sensor_quality_summary(
            group,
            sensor_columns
        )

        summary.insert(
            0,
            "acquisition_date",
            date
        )

        records.append(summary)

    if not records:
        return pd.DataFrame()

    return pd.concat(
        records,
        ignore_index=True
    )


# ======================================================
# 4. SEGMENT QUALITY SUMMARY
# ======================================================

def generate_segment_quality_summary(
    df,
    segment_column="segment_id",
    timestamp_column="timestamp",
    sampling_interval_seconds=1.0
):

    records = []

    for segment_id, group in df.groupby(
        segment_column,
        sort=False
    ):

        timestamps = pd.to_datetime(
            group[timestamp_column],
            utc=True,
            errors="raise"
        )

        empty_bins = (
            int(
                group["empty_bin_flag"]
                .fillna(False)
                .sum()
            )
            if "empty_bin_flag" in group.columns
            else None
        )

        observed_bins = (
            len(group) - empty_bins
            if empty_bins is not None
            else None
        )

        record = {

            "segment_id": segment_id,

            "start_timestamp": timestamps.min(),

            "end_timestamp": timestamps.max(),

            "total_bins": len(group),

            "observed_bins": observed_bins,

            "original_empty_bins": empty_bins,

            "elapsed_duration_seconds": (
                timestamps.max()
                - timestamps.min()
            ).total_seconds(),

            "represented_duration_seconds": (
                len(group)
                * sampling_interval_seconds
            )
        }

        if "operating_regime" in group.columns:

            record["unknown_regime_bins"] = int(
                group["operating_regime"]
                .eq("unknown")
                .sum()
            )

            record["steady_state_bins"] = int(
                group["operating_regime"]
                .eq("steady_state")
                .sum()
            )

        if "vision_available" in group.columns:

            record["vision_available_bins"] = int(
                group["vision_available"]
                .fillna(False)
                .sum()
            )

        records.append(record)

    return pd.DataFrame(records)


# ======================================================
# 5. REMAINING MISSING-VALUE GAPS
# ======================================================

def generate_remaining_gap_summary(
    df,
    sensor_columns,
    segment_column="segment_id",
    timestamp_column="timestamp",
    sampling_interval_seconds=1.0
):

    records = []

    for sensor in sensor_columns:

        candidates = [
            f"{sensor}_corrected",
            f"{sensor}_valid",
            sensor
        ]

        column = next(
            (
                c for c in candidates
                if c in df.columns
            ),
            None
        )

        if column is None:
            raise KeyError(sensor)

        for segment_id, group in df.groupby(
            segment_column,
            sort=False
        ):

            group = group.sort_values(
                timestamp_column
            )

            values = pd.to_numeric(
                group[column],
                errors="coerce"
            ).replace(
                [np.inf, -np.inf],
                np.nan
            )

            missing = (
                values.isna().to_numpy()
            )

            if not missing.any():
                continue

            padded = np.r_[
                False,
                missing,
                False
            ]

            changes = np.diff(
                padded.astype(np.int8)
            )

            starts = np.flatnonzero(
                changes == 1
            )

            ends = np.flatnonzero(
                changes == -1
            )

            for start, end in zip(
                starts,
                ends
            ):

                length = int(end - start)

                records.append({

                    "sensor": sensor,

                    "source_column": column,

                    "segment_id": segment_id,

                    "gap_start": group[
                        timestamp_column
                    ].iloc[start],

                    "gap_end": group[
                        timestamp_column
                    ].iloc[end - 1],

                    "missing_bins": length,

                    "represented_gap_seconds": (
                        length
                        * sampling_interval_seconds
                    ),

                    "boundary_gap": bool(
                        start == 0
                        or end == len(group)
                    )
                })

    return pd.DataFrame(
        records,
        columns=[
            "sensor",
            "source_column",
            "segment_id",
            "gap_start",
            "gap_end",
            "missing_bins",
            "represented_gap_seconds",
            "boundary_gap"
        ]
    )


# ======================================================
# 6. OPERATING CONDITION QUALITY
# ======================================================

def generate_operating_quality_summary(df):

    if "operating_regime" not in df.columns:
        return pd.DataFrame()

    summary = (
        df["operating_regime"]
        .value_counts(dropna=False)
        .rename_axis("operating_regime")
        .reset_index(name="observations")
    )

    summary["percentage"] = (
        100
        * summary["observations"]
        / len(df)
    )

    return summary


# ======================================================
# 7. COMPUTER VISION QUALITY
# ======================================================

def generate_vision_quality_summary(df):

    required = [
        "vision_available",
        "vision_detection_count"
    ]

    if not all(
        c in df.columns
        for c in required
    ):
        return {"available": False}

    available = (
        df["vision_available"]
        .fillna(False)
        .astype(bool)
    )

    count = pd.to_numeric(
        df["vision_detection_count"],
        errors="coerce"
    )

    return {

        "available": True,

        "total_bins": int(len(df)),

        "vision_available_bins": int(
            available.sum()
        ),

        "vision_unavailable_bins": int(
            (~available).sum()
        ),

        "valid_empty_detection_bins": int(
            (available & count.eq(0)).sum()
        ),

        "bins_with_detections": int(
            (available & count.gt(0)).sum()
        ),

        "unavailable_bins_with_count": int(
            (~available & count.notna()).sum()
        ),

        "available_bins_missing_count": int(
            (available & count.isna()).sum()
        ),

        "total_recorded_detections": int(
            count.where(available).sum()
        ),

        "vision_coverage_pct": (
            float(100 * available.mean())
        )
    }


# ======================================================
# 8. OUTLIER QUALITY SUMMARY
# ======================================================

def generate_outlier_quality_summary(
    df,
    sensor_columns
):

    records = []

    for sensor in sensor_columns:

        score_column = (
            f"{sensor}_robust_z"
        )

        flag_column = (
            f"{sensor}_outlier_flag"
        )

        if not all(
            c in df.columns
            for c in [
                score_column,
                flag_column
            ]
        ):
            continue

        scored = int(
            df[score_column].notna().sum()
        )

        flagged = int(
            df[flag_column]
            .fillna(False)
            .sum()
        )

        records.append({

            "sensor": sensor,

            "total_bins": len(df),

            "scored_bins": scored,

            "unscored_bins": (
                len(df) - scored
            ),

            "outlier_bins": flagged,

            "outlier_pct_of_scored": (
                100 * flagged / scored
                if scored
                else np.nan
            ),

            "maximum_absolute_robust_z": (
                df[score_column]
                .abs()
                .max()
            )
        })

    return pd.DataFrame(
        records,
        columns=[
            "sensor",
            "total_bins",
            "scored_bins",
            "unscored_bins",
            "outlier_bins",
            "outlier_pct_of_scored",
            "maximum_absolute_robust_z"
        ]
    )


# ======================================================
# 9. GENERATE COMPLETE QUALITY REPORT
# ======================================================

def generate_preprocessing_report(
    original,
    processed,
    sensor_columns,
    report_directory,
    segment_column="segment_id",
    timestamp_column="timestamp",
    sampling_interval_seconds=1.0,
    strict=True
):

    output_dir = Path(
        report_directory
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    integrity = (
        validate_preprocessing_integrity(
            original,
            processed,
            segment_column=segment_column,
            timestamp_column=timestamp_column,
            sampling_interval_seconds=(
                sampling_interval_seconds
            )
        )
    )

    sensor_summary = (
        generate_sensor_quality_summary(
            processed,
            sensor_columns
        )
    )

    daily_summary = (
        generate_daily_quality_summary(
            processed,
            sensor_columns,
            timestamp_column
        )
    )

    segment_summary = (
        generate_segment_quality_summary(
            processed,
            segment_column,
            timestamp_column,
            sampling_interval_seconds
        )
    )

    gap_summary = (
        generate_remaining_gap_summary(
            processed,
            sensor_columns,
            segment_column,
            timestamp_column,
            sampling_interval_seconds
        )
    )

    operating_summary = (
        generate_operating_quality_summary(
            processed
        )
    )

    vision_summary = (
        generate_vision_quality_summary(
            processed
        )
    )

    outlier_summary = (
        generate_outlier_quality_summary(
            processed,
            sensor_columns
        )
    )

    tables = {

        "sensor_preprocessing_quality.csv":
            sensor_summary,

        "daily_preprocessing_quality.csv":
            daily_summary,

        "segment_preprocessing_quality.csv":
            segment_summary,

        "remaining_missing_gaps.csv":
            gap_summary,

        "operating_regime_quality.csv":
            operating_summary,

        "outlier_quality_summary.csv":
            outlier_summary
    }

    for filename, table in tables.items():

        table.to_csv(
            output_dir / filename,
            index=False
        )

    consistency_checks = {}

    for column in [

        "modified_valid_bins",

        "unflagged_reconstructed_bins",

        "flagged_but_missing_bins",

        "flagged_existing_valid_bins"

    ]:

        consistency_checks[column] = int(
            sensor_summary[column]
            .fillna(0)
            .sum()
        )

    vision_consistent = (

        vision_summary.get(
            "unavailable_bins_with_count", 0
        ) == 0

        and vision_summary.get(
            "available_bins_missing_count", 0
        ) == 0
    )

    report = {

        "integrity": integrity,

        "sensor_channels": len(
            sensor_columns
        ),

        "total_reconstructed_sensor_values": int(
            sensor_summary[
                "reconstructed_bins"
            ].sum()
        ),

        "total_remaining_missing_sensor_values": int(
            sensor_summary[
                "remaining_missing_bins"
            ].sum()
        ),

        "remaining_gap_runs": int(
            len(gap_summary)
        ),

        "consistency_checks": (
            consistency_checks
        ),

        "vision_quality": vision_summary,

        "quality_checks_passed": bool(

            all(
                value == 0
                for value in
                consistency_checks.values()
            )

            and vision_consistent
        )
    }

    with (
        output_dir
        / "preprocessing_quality_report.json"
    ).open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    if strict and not report[
        "quality_checks_passed"
    ]:

        raise RuntimeError(
            "Preprocessing quality checks failed. "
            f"Inspect reports in {output_dir}"
        )

    return report