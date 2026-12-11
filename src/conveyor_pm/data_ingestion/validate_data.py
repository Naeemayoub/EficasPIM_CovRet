
"""
Data validation module for PIM_CovRet.

Responsibilities:
    - Preserve source file and row information.
    - Standardize sensor column names.
    - Validate required sensor columns.
    - Normalize timestamps to UTC.
    - Convert numerical sensor measurements.
    - Identify missing and potentially invalid values.
    - Identify motor operating states.
    - Separate valid and rejected observations.
"""

import numpy as np
import pandas as pd

from .schema import (
    standardize_columns,
    validate_required_columns
)

from .timestamp_parser import normalize_timestamps


def validate_data(
    df,
    schema,
    timestamp_column="timestamp",
    timezone="UTC",
    time_series=True,
    source_file=None
):

    # ==================================================
    # 1. COPY ORIGINAL DATA
    # ==================================================

    df = df.copy()

    # ==================================================
    # 2. STANDARDIZE COLUMN NAMES
    # ==================================================

    aliases = schema.get("aliases", {})

    df = standardize_columns(
        df,
        aliases
    )

    # ==================================================
    # 3. PRESERVE DATA PROVENANCE
    # ==================================================

    df["source_file"] = source_file

    df["source_row"] = np.arange(
        1, len(df) + 1
    )

    # ==================================================
    # 4. VALIDATE REQUIRED COLUMNS
    # ==================================================

    required_columns = schema.get(
        "required", []
    )

    validate_required_columns(
        df,
        required_columns
    )

    # ==================================================
    # 5. NORMALIZE TIMESTAMPS
    # ==================================================

    if time_series:

        timestamp_column = aliases.get(
            timestamp_column,
            timestamp_column
        )

        df = normalize_timestamps(
            df,
            timestamp_column=timestamp_column,
            timezone=timezone
        )

    # ==================================================
    # 6. CONVERT NUMERICAL SENSOR VALUES
    # ==================================================

    numeric_columns = schema.get(
        "numeric", []
    )

    for column in numeric_columns:

        if column not in df.columns:
            continue

        original_values = df[column].copy()

        numeric_values = pd.to_numeric(
            original_values,
            errors="coerce"
        )

        numeric_values = numeric_values.replace(
            [np.inf, -np.inf],
            np.nan
        )

        # Identify values that could not be converted.
        df[f"{column}_parse_error"] = (
            original_values.notna()
            & numeric_values.isna()
        )

        df[column] = numeric_values

    # ==================================================
    # 7. VALIDATE HUMIDITY MEASUREMENTS
    # ==================================================

    humidity_columns = [
        "humidity_internal_pct",
        "humidity_external_pct"
    ]

    for column in humidity_columns:

        if column not in df.columns:
            continue

        df[f"{column}_missing_flag"] = (
            df[column].isna()
        )

        df[f"{column}_zero_flag"] = (
            df[column].eq(0)
        )

        df[f"{column}_range_flag"] = (
            df[column].lt(0)
            | df[column].gt(100)
        )

    # ==================================================
    # 8. VALIDATE BELT TENSION
    # ==================================================

    if "belt_tension_n" in df.columns:

        df["tension_missing_flag"] = (
            df["belt_tension_n"].isna()
        )

        df["tension_zero_flag"] = (
            df["belt_tension_n"].eq(0)
        )

        df["tension_negative_flag"] = (
            df["belt_tension_n"].lt(0)
        )

        df["tension_nonpositive_flag"] = (
            df["belt_tension_n"].le(0)
        )

    # ==================================================
    # 9. VALIDATE VIBRATION MEASUREMENTS
    # ==================================================

    vibration_columns = [
        "vibration_fatigue_m_s",
        "vibration_impact_m_s2"
    ]

    for column in vibration_columns:

        if column not in df.columns:
            continue

        df[f"{column}_missing_flag"] = (
            df[column].isna()
        )

        df[f"{column}_negative_flag"] = (
            df[column].lt(0)
        )

    # ==================================================
    # 10. IDENTIFY MOTOR OPERATING STATE
    # ==================================================

    if "motor_speed_rpm" in df.columns:

        conditions = [

            df["motor_speed_rpm"].isna(),

            df["motor_speed_rpm"].eq(0),

            df["motor_speed_rpm"].notna()
            & df["motor_speed_rpm"].ne(0)
        ]

        states = [
            "unknown",
            "stopped",
            "running"
        ]

        df["operating_state"] = np.select(
            conditions,
            states,
            default="unknown"
        )

    # ==================================================
    # 11. SEPARATE VALID AND REJECTED DATA
    # ==================================================

    if time_series:

        valid_timestamp = df["timestamp"].notna()

        validated = df.loc[
            valid_timestamp
        ].copy()

        rejected = df.loc[
            ~valid_timestamp
        ].copy()

        rejected["rejection_reason"] = (
            "invalid_timestamp"
        )

        # Sort valid observations chronologically.
        validated = validated.sort_values(
            "timestamp",
            kind="stable"
        )

        # Flag duplicate timestamps without deleting them.
        validated["duplicate_timestamp"] = (
            validated["timestamp"].duplicated(
                keep=False
            )
        )

    else:

        # Non-time-series data, such as product references.
        validated = df.copy()

        rejected = df.iloc[0:0].copy()

        rejected["rejection_reason"] = pd.Series(
            dtype="object"
        )

    # ==================================================
    # 12. RESET DATAFRAME INDEX
    # ==================================================

    validated = validated.reset_index(
        drop=True
    )

    rejected = rejected.reset_index(
        drop=True
    )

    # ==================================================
    # 13. VERIFY ROW CONSERVATION
    # ==================================================

    if len(validated) + len(rejected) != len(df):

        raise RuntimeError(
            "Data validation row conservation failed."
        )

    return validated, rejected
