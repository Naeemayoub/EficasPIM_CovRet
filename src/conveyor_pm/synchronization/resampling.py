
"""
Sensor resampling module for PIM_CovRet.

Responsibilities:
    - Segment-wise numerical aggregation.
    - Vibration peak preservation.
    - Raw and quality-filtered sensor aggregates.
    - Sensor-specific observation counts.
    - Computer vision observation selection.
    - Quality flag propagation.
    - Empty time-bin preservation.
    - Observation conservation.

No interpolation or missing-value imputation.
"""

import numpy as np
import pandas as pd


# ======================================================
# 1. QUALITY FILTERING RULES
# ======================================================

def get_sensor_validity_mask(values, column):
    """
    Return a candidate validity mask.

    These rules identify measurements suitable
    for selected physical calculations.

    Raw measurements are always retained.
    """

    valid = values.notna() & np.isfinite(values)

    humidity_columns = [
        "humidity_internal_pct",
        "humidity_external_pct"
    ]

    temperature_columns = [
        "temperature_internal_c",
        "temperature_external_c",
        "temperature_vibration_sensor_c"
    ]

    vibration_columns = [
        "vibration_fatigue_m_s",
        "vibration_impact_m_s2"
    ]

    if column in humidity_columns:

        # Provisional laboratory quality rule.
        valid &= values.gt(0) & values.le(100)

    elif column == "belt_tension_n":

        # Positive-tension candidate measurements.
        # Nonpositive values remain in raw aggregates.
        valid &= values.gt(0)

    elif column in temperature_columns:

        # Zero temperature is suspicious in this
        # laboratory dataset, but not universally invalid.
        valid &= values.ne(0)

    elif column in vibration_columns:

        valid &= values.ge(0)

    elif column in [
        "motor_voltage_v",
        "motor_current_a"
    ]:

        valid &= values.ge(0)

    # Signed motor speed, encoder speed and frequency
    # are deliberately preserved.

    return valid


# ======================================================
# 2. NUMERICAL SENSOR AGGREGATION
# ======================================================

def aggregate_numeric_sensors(
    aligned_df,
    mean_columns,
    maximum_columns,
    segment_column="segment_id"
):
    """
    Aggregate numerical sensors within each
    segment-time bin.

    Main sensor columns retain raw aggregates.

    Additional _valid columns contain candidate
    quality-filtered aggregates.
    """

    keys = [
        segment_column,
        "aligned_timestamp"
    ]

    overlap = set(mean_columns) & set(maximum_columns)

    if overlap:

        raise ValueError(
            f"Conflicting aggregation rules: {overlap}"
        )

    sensor_columns = (
        list(mean_columns)
        + list(maximum_columns)
    )

    missing_columns = [

        column

        for column in keys + sensor_columns

        if column not in aligned_df.columns
    ]

    if missing_columns:

        raise KeyError(
            f"Missing resampling columns: "
            f"{missing_columns}"
        )

    working = aligned_df[keys].copy()

    aggregation_rules = {}

    for column in sensor_columns:

        values = pd.to_numeric(

            aligned_df[column],

            errors="coerce"

        ).replace(
            [np.inf, -np.inf],
            np.nan
        )

        validity_mask = get_sensor_validity_mask(
            values,
            column
        )

        # Preserve unfiltered numerical measurements.
        working[column] = values

        # Alternative quality-filtered representation.
        working[f"{column}_valid"] = (
            values.where(validity_mask)
        )

        working[f"{column}_valid_count"] = (
            validity_mask.astype("int64")
        )

        working[f"{column}_observed_count"] = (
            values.notna().astype("int64")
        )

        working[f"{column}_suspect_count"] = (

            values.notna()

            & ~validity_mask

        ).astype("int64")

        if column in maximum_columns:

            method = "max"

        else:

            method = "mean"

        aggregation_rules[column] = method

        aggregation_rules[
            f"{column}_valid"
        ] = method

        aggregation_rules[
            f"{column}_valid_count"
        ] = "sum"

        aggregation_rules[
            f"{column}_observed_count"
        ] = "sum"

        aggregation_rules[
            f"{column}_suspect_count"
        ] = "sum"

    aggregated = (

        working.groupby(

            keys,

            sort=False,

            observed=True

        ).agg(aggregation_rules)

        .reset_index()
    )

    return aggregated


# ======================================================
# 3. QUALITY FLAG AGGREGATION
# ======================================================

def aggregate_quality_flags(
    aligned_df,
    flag_suffixes=None,
    segment_column="segment_id"
):
    """
    Propagate source quality flags to time bins.

    A flag is true when at least one source
    observation in the bin contains that flag.
    """

    if flag_suffixes is None:

        flag_suffixes = [
            "_flag",
            "_parse_error"
        ]

    keys = [
        segment_column,
        "aligned_timestamp"
    ]

    excluded_columns = {
        "empty_bin_flag",
        "observed_bin_flag",
        "multiple_observations_flag",
        "boundary_bin_flag"
    }

    flag_columns = [

        column

        for column in aligned_df.columns

        if column.endswith(tuple(flag_suffixes))

        and column not in excluded_columns

        and pd.api.types.is_bool_dtype(
            aligned_df[column]
        )
    ]

    additional_flags = [
        "duplicate_timestamp",
        "combined_duplicate_timestamp"
    ]

    for column in additional_flags:

        if (
            column in aligned_df.columns
            and column not in flag_columns
        ):

            flag_columns.append(column)

    if not flag_columns:

        return aligned_df[keys].drop_duplicates()

    working = aligned_df[
        keys + flag_columns
    ].copy()

    # Prefix source flags to distinguish them from
    # newly calculated synchronization flags.
    rename_map = {

        column: f"source_{column}"

        for column in flag_columns
    }

    working = working.rename(
        columns=rename_map
    )

    renamed_flags = list(
        rename_map.values()
    )

    aggregated = (

        working.groupby(

            keys,

            sort=False,

            observed=True

        )[renamed_flags]

        .any()

        .reset_index()
    )

    return aggregated


# ======================================================
# 4. COMPUTER VISION RESAMPLING
# ======================================================

def aggregate_vision_observations(
    aligned_df,
    vision_columns,
    availability_column="vision_available",
    segment_column="segment_id"
):
    """
    Select the latest valid vision observation
    within each time bin.

    All vision descriptors are selected from
    the same source observation.

    No forward filling or interpolation.
    """

    keys = [
        segment_column,
        "aligned_timestamp"
    ]

    required_columns = (

        keys

        + [
            "original_timestamp",
            availability_column
        ]

        + list(vision_columns)
    )

    missing_columns = [

        column

        for column in required_columns

        if column not in aligned_df.columns
    ]

    if missing_columns:

        raise KeyError(
            f"Missing vision columns: "
            f"{missing_columns}"
        )

    working = aligned_df.copy()

    working["_vision_valid"] = (

        working[availability_column]

        .eq(True)

        .fillna(False)
    )

    # Count valid and unavailable vision records.
    summary = (

        working.groupby(

            keys,

            sort=False,

            observed=True

        ).agg(

            vision_source_rows=(
                availability_column,
                "size"
            ),

            vision_valid_observation_count=(
                "_vision_valid",
                "sum"
            )
        )

        .reset_index()
    )

    summary[
        "vision_unavailable_observation_count"
    ] = (

        summary["vision_source_rows"]

        - summary[
            "vision_valid_observation_count"
        ]
    )

    # Retain only valid vision observations.
    valid = working.loc[
        working["_vision_valid"]
    ].copy()

    sort_columns = keys + [
        "original_timestamp"
    ]

    if "source_row" in valid.columns:

        sort_columns.append("source_row")

    valid = valid.sort_values(

        sort_columns,

        kind="stable"
    )

    # Select a complete row, not the last
    # nonmissing value of each individual column.
    selected = valid.drop_duplicates(

        subset=keys,

        keep="last"
    )

    provenance_columns = [

        column

        for column in [
            "source_file",
            "source_row"
        ]

        if column in selected.columns
    ]

    selected_columns = (

        keys

        + ["original_timestamp"]

        + provenance_columns

        + list(vision_columns)
    )

    selected = selected[
        selected_columns
    ].copy()

    selected = selected.rename(

        columns={

            "original_timestamp":
                "vision_observation_timestamp",

            "source_file":
                "vision_source_file",

            "source_row":
                "vision_source_row"
        }
    )

    summary = summary.merge(

        selected,

        on=keys,

        how="left",

        validate="one_to_one"
    )

    summary["vision_available"] = (

        summary[
            "vision_valid_observation_count"
        ].gt(0)
    )

    return summary


# ======================================================
# 5. SOURCE TIMESTAMP PROVENANCE
# ======================================================

def aggregate_timestamp_provenance(
    aligned_df,
    segment_column="segment_id"
):
    """
    Preserve the original timestamp range
    represented by each time bin.
    """

    keys = [
        segment_column,
        "aligned_timestamp"
    ]

    provenance = (

        aligned_df.groupby(

            keys,

            sort=False,

            observed=True

        ).agg(

            first_original_timestamp=(
                "original_timestamp",
                "min"
            ),

            last_original_timestamp=(
                "original_timestamp",
                "max"
            ),

            mean_alignment_offset_ms=(
                "alignment_offset_ms",
                "mean"
            ),

            maximum_alignment_offset_ms=(
                "alignment_offset_ms",
                "max"
            )
        )

        .reset_index()
    )

    return provenance


# ======================================================
# 6. SEGMENT METADATA
# ======================================================

def attach_segment_metadata(
    grid,
    aligned_df,
    metadata_columns,
    segment_column="segment_id"
):
    """
    Attach metadata that is constant within
    an acquisition segment.
    """

    columns = [

        column

        for column in metadata_columns

        if column in aligned_df.columns

        and column != segment_column
    ]

    if not columns:

        return grid.copy()

    grouped = aligned_df.groupby(
        segment_column,
        sort=False,
        observed=True
    )

    for column in columns:

        unique_counts = grouped[
            column
        ].nunique(dropna=False)

        if unique_counts.gt(1).any():

            raise ValueError(

                f"Metadata column '{column}' "
                "is not constant within a segment."
            )

    metadata = (

        aligned_df[
            [segment_column] + columns
        ]

        .drop_duplicates(
            subset=[segment_column]
        )
    )

    return grid.merge(

        metadata,

        on=segment_column,

        how="left",

        validate="many_to_one"
    )


# ======================================================
# 7. MAIN RESAMPLING FUNCTION
# ======================================================

def resample_sensor_data(
    aligned_df,
    grid_df,
    config
):
    """
    Resample all sensor channels using
    the synchronization configuration.

    Returns
    -------
    pandas.DataFrame
        One row per segment-time bin.
    """

    sync_config = config["synchronization"]

    aggregation_config = config["aggregation"]

    vision_config = config["vision"]

    segment_column = sync_config.get(

        "grouping_column",

        "segment_id"
    )

    keys = [
        segment_column,
        "aligned_timestamp"
    ]

    if aligned_df.empty or grid_df.empty:

        raise ValueError(
            "Aligned data and grid must not be empty."
        )

    if grid_df.duplicated(keys).any():

        raise ValueError(
            "Duplicate segment-time grid keys."
        )

    # --------------------------------------------------
    # Step 1: Copy the regular grid.
    # --------------------------------------------------

    result = grid_df.copy()

    # Verify that grid counts match the source data.
    actual_counts = (

        aligned_df.groupby(keys)

        .size()

        .rename("_actual_count")

        .reset_index()
    )

    count_check = result[
        keys + ["source_observation_count"]
    ].merge(

        actual_counts,

        on=keys,

        how="outer",

        validate="one_to_one"
    )

    if count_check[
        "source_observation_count"
    ].isna().any():

        raise RuntimeError(
            "Source observations exist outside the grid."
        )

    if not count_check[
        "source_observation_count"
    ].eq(

        count_check["_actual_count"].fillna(0)

    ).all():

        raise RuntimeError(
            "Grid observation counts are inconsistent."
        )

    # --------------------------------------------------
    # Step 2: Numerical sensor aggregation.
    # --------------------------------------------------

    numeric = aggregate_numeric_sensors(

        aligned_df,

        mean_columns=aggregation_config.get(
            "mean", []
        ),

        maximum_columns=aggregation_config.get(
            "maximum", []
        ),

        segment_column=segment_column
    )

    result = result.merge(

        numeric,

        on=keys,

        how="left",

        validate="one_to_one"
    )

    # --------------------------------------------------
    # Step 3: Source quality flags.
    # --------------------------------------------------

    quality_flags = aggregate_quality_flags(

        aligned_df,

        flag_suffixes=aggregation_config.get(
            "quality_flag_suffixes",
            ["_flag", "_parse_error"]
        ),

        segment_column=segment_column
    )

    result = result.merge(

        quality_flags,

        on=keys,

        how="left",

        validate="one_to_one"
    )

    # --------------------------------------------------
    # Step 4: Timestamp provenance.
    # --------------------------------------------------

    provenance = aggregate_timestamp_provenance(

        aligned_df,

        segment_column=segment_column
    )

    result = result.merge(

        provenance,

        on=keys,

        how="left",

        validate="one_to_one"
    )

    # --------------------------------------------------
    # Step 5: Computer vision alignment.
    # --------------------------------------------------

    if vision_config.get("enabled", False):

        vision = aggregate_vision_observations(

            aligned_df,

            vision_columns=vision_config[
                "columns"
            ],

            availability_column=vision_config.get(

                "availability_column",

                "vision_available"
            ),

            segment_column=segment_column
        )

        result = result.merge(

            vision,

            on=keys,

            how="left",

            validate="one_to_one"
        )

        result["vision_available"] = (

            result["vision_available"]

            .astype("boolean")

            .fillna(False)
        )

        result["vision_missing_flag"] = (

            result["observed_bin_flag"]

            & ~result["vision_available"]
        )

        result["vision_unavailable_flag"] = (

            ~result["vision_available"]
        )

    # --------------------------------------------------
    # Step 6: Attach segment metadata.
    # --------------------------------------------------

    result = attach_segment_metadata(

        result,

        aligned_df,

        metadata_columns=aggregation_config.get(
            "metadata", []
        ),

        segment_column=segment_column
    )

    # --------------------------------------------------
    # Step 7: Fill metadata counts only.
    # --------------------------------------------------

    count_columns = [

        column

        for column in result.columns

        if column.endswith(
            (
                "_valid_count",
                "_observed_count",
                "_suspect_count",
                "_observation_count"
            )
        )

        or column == "vision_source_rows"
    ]

    for column in count_columns:

        result[column] = (

            result[column]

            .fillna(0)

            .astype("int64")
        )

    # Source quality flags are unknown when
    # no original observation exists.
    source_flag_columns = [

        column

        for column in quality_flags.columns

        if column not in keys
    ]

    for column in source_flag_columns:

        result[column] = (
            result[column].astype("boolean")
        )

    # --------------------------------------------------
    # Step 8: Recalculate operating conditions.
    # --------------------------------------------------

    if "motor_speed_rpm" in result.columns:

        speed = result["motor_speed_rpm"]

        result["operating_state"] = np.select(

            [
                speed.isna(),
                speed.eq(0),
                speed.gt(0),
                speed.lt(0)
            ],

            [
                "unknown",
                "stopped",
                "forward",
                "reverse"
            ],

            default="unknown"
        )

    # --------------------------------------------------
    # Step 9: Establish output timestamps.
    # --------------------------------------------------

    result["timestamp"] = (
        result["aligned_timestamp"]
    )

    # Use this timestamp for causal availability.
    result["data_available_timestamp"] = (
        result["bin_end_timestamp"]
    )

    result = result.sort_values(

        [
            segment_column,
            "timestamp"
        ],

        kind="stable"

    ).reset_index(drop=True)

    # --------------------------------------------------
    # Step 10: Final consistency checks.
    # --------------------------------------------------

    if len(result) != len(grid_df):

        raise RuntimeError(
            "Resampling changed the grid dimensions."
        )

    if result.duplicated(keys).any():

        raise RuntimeError(
            "Duplicate synchronized time bins."
        )

    if (

        result["source_observation_count"].sum()

        != len(aligned_df)
    ):

        raise RuntimeError(
            "Observation conservation failed."
        )

    sensor_columns = (

        aggregation_config.get("mean", [])

        + aggregation_config.get("maximum", [])
    )

    empty_rows = result["empty_bin_flag"]

    if result.loc[

        empty_rows,

        sensor_columns

    ].notna().any().any():

        raise RuntimeError(
            "Unexpected sensor values in empty bins."
        )

    return result