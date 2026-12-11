
"""
Timestamp parsing and normalization.

Converts timestamps from different acquisition
systems into a common UTC time reference.
"""

import pandas as pd


def parse_timestamp(value, timezone="UTC"):

    if pd.isna(value):
        return pd.NaT

    try:

        timestamp = pd.Timestamp(value)

        if pd.isna(timestamp):
            return pd.NaT

        # Localize timestamps without timezone information.
        if timestamp.tzinfo is None:

            timestamp = timestamp.tz_localize(
                timezone,
                ambiguous="NaT",
                nonexistent="NaT"
            )

        if pd.isna(timestamp):
            return pd.NaT

        # Convert timezone-aware timestamps to UTC.
        return timestamp.tz_convert("UTC")

    except (ValueError, TypeError, OverflowError):

        return pd.NaT


def normalize_timestamps(
    df,
    timestamp_column="timestamp",
    timezone="UTC"
):

    df = df.copy()

    if timestamp_column not in df.columns:

        raise KeyError(
            f"Timestamp column not found: "
            f"{timestamp_column}"
        )

    # Preserve original timestamp values.
    df["timestamp_raw"] = df[
        timestamp_column
    ].copy()

    # Parse individual timestamps.
    parsed_timestamps = df[
        timestamp_column
    ].apply(
        lambda value: parse_timestamp(
            value,
            timezone=timezone
        )
    )

    # Ensure consistent UTC datetime datatype.
    df["timestamp"] = pd.to_datetime(
        parsed_timestamps,
        utc=True,
        errors="coerce"
    )

    # Identify successfully parsed timestamps.
    df["timestamp_valid"] = (
        df["timestamp"].notna()
    )

    return df