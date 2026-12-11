
"""
Data quality feature engineering for conveyor predictive maintenance.

Quality indicators describe measurement availability and feature
eligibility. They are not equipment health scores or calibrated
prediction confidence estimates.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .feature_utils import (
    finite_numeric,
    require_columns,
    validate_temporal_input,
    validate_feature_output,
)


DEFAULT_SENSOR_GROUPS = {
    "electrical": [
        "motor_voltage_v",
        "motor_current_a",
        "motor_frequency_hz",
    ],
    "mechanical": [
        "motor_speed_rpm",
        "encoder_rpm",
    ],
    "tension": [
        "belt_tension_n",
    ],
    "vibration": [
        "vibration_fatigue_m_s",
        "vibration_impact_m_s2",
    ],
    "thermal": [
        "temperature_internal_c",
        "temperature_external_c",
        "temperature_vibration_sensor_c",
    ],
    "humidity": [
        "humidity_internal_pct",
        "humidity_external_pct",
    ],
}

DEFAULT_CORE_GROUPS = (
    "electrical",
    "mechanical",
    "tension",
    "vibration",
    "thermal",
)

DEFAULT_REQUIRED_SENSORS = (
    "motor_speed_rpm",
    "encoder_rpm",
    "motor_current_a",
)

DEFAULT_WINDOWS = (10, 30, 60, 300)


def validate_fraction(value, name):
    """Validate a fractional threshold."""

    value = float(value)

    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1.")

    return value


def boolean_mask(values, index, name):
    """
    Convert an explicitly supplied mask to nullable Boolean.

    Unknown values remain unknown.
    """

    if not isinstance(values, pd.Series):
        raise TypeError(f"{name} must be a pandas Series.")

    if not values.index.equals(index):
        raise ValueError(f"Index mismatch in {name}.")

    valid = values.dropna()

    if not valid.isin([True, False, 0, 1]).all():
        raise ValueError(f"Invalid Boolean values in {name}.")

    return values.astype("boolean")


def safe_fraction(numerator, denominator):
    """Return NaN when the denominator is zero."""

    numerator = numerator.astype(float)

    if np.isscalar(denominator):
        if denominator == 0:
            return pd.Series(
                np.nan,
                index=numerator.index,
                dtype=float,
            )

        return numerator / denominator

    denominator = denominator.astype(float)

    return numerator.div(
        denominator.where(denominator > 0)
    )


def unique_sensors(sensor_groups):
    """Return unique sensor names while preserving order."""

    return list(
        dict.fromkeys(
            sensor
            for sensors in sensor_groups.values()
            for sensor in sensors
        )
    )


def get_sensor_quality(df, sensor, mode):
    """
    Obtain measured, reconstructed and effective availability.

    Causal mode uses only the validated measured channel.
    Offline mode requires explicit reconstruction provenance.
    """

    valid_column = f"{sensor}_valid"

    require_columns(df, [valid_column])

    measured = finite_numeric(
        df[valid_column]
    ).notna()

    if mode == "causal":

        reconstructed = pd.Series(
            False,
            index=df.index,
            dtype=bool,
        )

        available = measured.copy()

    elif mode == "offline":

        corrected_column = f"{sensor}_corrected"
        imputed_column = f"{sensor}_imputed_flag"

        require_columns(
            df,
            [corrected_column, imputed_column],
        )

        corrected = finite_numeric(
            df[corrected_column]
        ).notna()

        imputed = boolean_mask(
            df[imputed_column],
            df.index,
            imputed_column,
        )

        if imputed.isna().any():
            raise ValueError(
                f"Unknown reconstruction provenance: {sensor}"
            )

        imputed = imputed.astype(bool)

        if (measured & imputed).any():
            raise ValueError(
                f"Measured values marked reconstructed: {sensor}"
            )

        if (imputed & ~corrected).any():
            raise ValueError(
                f"Reconstruction flag without value: {sensor}"
            )

        if (corrected & ~measured & ~imputed).any():
            raise ValueError(
                f"Unflagged reconstructed values: {sensor}"
            )

        if (measured & ~corrected).any():
            raise ValueError(
                f"Measured values lost in preprocessing: {sensor}"
            )

        reconstructed = corrected & imputed
        available = corrected

    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return {
        "measured": measured.astype(bool),
        "reconstructed": reconstructed.astype(bool),
        "available": available.astype(bool),
        "unavailable": (~available).astype(bool),
    }


def calculate_temporal_completeness(
    df,
    timestamp_column="timestamp",
    segment_column="segment_id",
    sampling_interval_seconds=1.0,
    window_seconds=DEFAULT_WINDOWS,
):
    """
    Determine trailing temporal initialization eligibility.

    A complete window requires consecutive grid observations
    within the same acquisition segment.

    Missing sensor measurements do not break the time grid.
    Missing timestamps do break the consecutive sequence.
    """

    interval = float(sampling_interval_seconds)

    if not np.isfinite(interval) or interval <= 0:
        raise ValueError("Sampling interval must be positive.")

    timestamps = validate_temporal_input(
        df,
        timestamp_column=timestamp_column,
        segment_column=segment_column,
    )

    work = pd.DataFrame(
        {
            "segment": df[segment_column],
            "time": timestamps,
        },
        index=df.index,
    )

    work = work.sort_values(
        ["segment", "time"],
        kind="stable",
    )

    dt = (
        work.groupby("segment", sort=False)["time"]
        .diff()
        .dt.total_seconds()
    )

    consecutive = pd.Series(
        np.isclose(
            dt.to_numpy(dtype=float),
            interval,
            rtol=0,
            atol=1e-6,
        ),
        index=work.index,
    )

    block_id = (~consecutive).cumsum()

    consecutive_count = (
        work.groupby(block_id, sort=False)
        .cumcount()
        .add(1)
        .reindex(df.index)
    )

    result = {
        "quality_feat_consecutive_grid_bins":
            consecutive_count.astype("int32")
    }

    for window in window_seconds:

        window = float(window)

        if not np.isfinite(window) or window <= 0:
            raise ValueError("Window must be positive.")

        bins = window / interval

        if not np.isclose(bins, round(bins)):
            raise ValueError(
                "Window must be divisible by sampling interval."
            )

        bins = int(round(bins))
        label = f"{window:g}s"

        result[
            f"quality_feat_window_{label}_complete_flag"
        ] = consecutive_count.ge(bins)

        result[
            f"quality_feat_window_{label}_warmup_fraction"
        ] = consecutive_count.div(bins).clip(upper=1.0)

    return pd.DataFrame(result, index=df.index)


def calculate_analytical_quality(
    df,
    feature_columns,
    applicability_masks=None,
    reconstruction_masks=None,
    coverage_masks=None,
    mode="causal",
):
    """
    Calculate analytical feature quality using explicit masks.

    Mask meanings:
        True  = condition established
        False = condition absent
        NA    = condition unknown

    Unregistered applicability is unknown, not inapplicable.

    Reconstruction masks describe feature-level dependencies,
    including dependencies propagated through temporal windows.
    """

    if mode not in {"causal", "offline"}:
        raise ValueError("Invalid feature mode.")

    feature_columns = list(feature_columns)

    if not feature_columns:
        raise ValueError("No analytical features supplied.")

    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError("Duplicate analytical feature names.")

    require_columns(df, feature_columns)

    applicability_masks = applicability_masks or {}
    reconstruction_masks = reconstruction_masks or {}
    coverage_masks = coverage_masks or {}

    feature_set = set(feature_columns)

    for name, mapping in (
        ("applicability", applicability_masks),
        ("reconstruction", reconstruction_masks),
        ("coverage", coverage_masks),
    ):
        unknown = set(mapping) - feature_set

        if unknown:
            raise ValueError(
                f"Unknown features in {name} masks: {unknown}"
            )

    index = df.index

    counters = {
        name: np.zeros(len(df), dtype=np.int32)
        for name in [
            "available",
            "applicable",
            "applicable_available",
            "applicable_missing",
            "inapplicable",
            "unknown_applicability",
            "unknown_applicability_missing",
            "coverage_eligible",
            "coverage_ineligible",
            "coverage_unknown",
            "reconstruction_dependent",
            "reconstruction_unknown",
        ]
    }

    unknown_mask = pd.Series(
        pd.NA,
        index=index,
        dtype="boolean",
    )

    def add(name, mask):
        counters[name] += (
            mask.fillna(False)
            .to_numpy(dtype=np.int32)
        )

    for feature in feature_columns:

        values = finite_numeric(df[feature])
        available = values.notna()

        applicability = boolean_mask(
            applicability_masks.get(feature, unknown_mask),
            index,
            f"{feature}: applicability",
        )

        coverage = boolean_mask(
            coverage_masks.get(feature, unknown_mask),
            index,
            f"{feature}: coverage",
        )

        dependency = boolean_mask(
            reconstruction_masks.get(feature, unknown_mask),
            index,
            f"{feature}: reconstruction",
        )

        applicable = applicability.eq(True).fillna(False)
        inapplicable = applicability.eq(False).fillna(False)
        unknown = applicability.isna()

        if (inapplicable & available).any():
            raise ValueError(
                f"Inapplicable feature contains values: {feature}"
            )

        if (
            coverage.eq(False).fillna(False) & available
        ).any():
            raise ValueError(
                f"Feature available despite ineligible coverage: "
                f"{feature}"
            )

        if mode == "causal":
            if dependency.eq(True).fillna(False).any():
                raise ValueError(
                    f"Causal feature depends on reconstruction: "
                    f"{feature}"
                )

        add("available", available)
        add("applicable", applicable)
        add("applicable_available", applicable & available)
        add("applicable_missing", applicable & ~available)
        add("inapplicable", inapplicable)
        add("unknown_applicability", unknown)

        add(
            "unknown_applicability_missing",
            unknown & ~available,
        )

        add(
            "coverage_eligible",
            coverage.eq(True),
        )

        add(
            "coverage_ineligible",
            coverage.eq(False),
        )

        add(
            "coverage_unknown",
            coverage.isna(),
        )

        add(
            "reconstruction_dependent",
            dependency.eq(True).fillna(False) & available,
        )

        add(
            "reconstruction_unknown",
            dependency.isna() & available,
        )

    counts = {
        name: pd.Series(values, index=index)
        for name, values in counters.items()
    }

    result = {
        f"quality_feat_analytical_{name}_count": values
        for name, values in counts.items()
    }

    result["quality_feat_analytical_feature_count"] = (
        len(feature_columns)
    )

    result["quality_feat_analytical_global_availability"] = (
        safe_fraction(
            counts["available"],
            len(feature_columns),
        )
    )

    result["quality_feat_analytical_applicable_availability"] = (
        safe_fraction(
            counts["applicable_available"],
            counts["applicable"],
        )
    )

    result["quality_feat_applicability_known_fraction"] = (
        1.0
        - safe_fraction(
            counts["unknown_applicability"],
            len(feature_columns),
        )
    )

    result["quality_feat_analytical_reconstruction_fraction"] = (
        safe_fraction(
            counts["reconstruction_dependent"],
            counts["available"],
        )
    )

    result["quality_feat_analytical_provenance_known_fraction"] = (
        safe_fraction(
            counts["available"]
            - counts["reconstruction_unknown"],
            counts["available"],
        )
    )

    result["quality_feat_analytical_dependency_flag"] = (
        counts["reconstruction_dependent"].gt(0)
    )

    result["quality_feat_analytical_provenance_complete_flag"] = (
        counts["reconstruction_unknown"].eq(0)
        & counts["available"].gt(0)
    )

    return pd.DataFrame(result, index=index)


def generate_quality_features(
    df,
    mode="causal",
    sensor_groups=None,
    core_groups=DEFAULT_CORE_GROUPS,
    required_sensors=DEFAULT_REQUIRED_SENSORS,
    optional_groups=None,
    minimum_core_coverage=0.80,
    timestamp_column="timestamp",
    segment_column="segment_id",
    sampling_interval_seconds=1.0,
    window_seconds=DEFAULT_WINDOWS,
    vision_enabled=True,
    vision_availability_column="vision_available",
    vision_detection_count_column="vision_detection_count",
    require_vision=False,
    require_complete_temporal_window=False,
    required_temporal_window_seconds=60,
    analytical_feature_columns=None,
    applicability_masks=None,
    reconstruction_masks=None,
    coverage_masks=None,
):
    """
    Generate sensor, subsystem, temporal and analytical quality.

    No original columns are overwritten.
    No sensor reconstruction is performed.
    No model parameters are fitted.
    """

    if mode not in {"causal", "offline"}:
        raise ValueError(f"Invalid mode: {mode}")

    minimum_core_coverage = validate_fraction(
        minimum_core_coverage,
        "minimum_core_coverage",
    )

    validate_temporal_input(
        df,
        timestamp_column=timestamp_column,
        segment_column=segment_column,
    )

    sensor_groups = (
        DEFAULT_SENSOR_GROUPS
        if sensor_groups is None
        else sensor_groups
    )

    sensor_groups = {
        name: list(sensors)
        for name, sensors in sensor_groups.items()
    }

    optional_groups = optional_groups or {}

    core_groups = list(core_groups)
    required_sensors = list(required_sensors)

    if not core_groups:
        raise ValueError("At least one core group is required.")

    for group in core_groups:
        if group not in sensor_groups:
            raise KeyError(f"Unknown core group: {group}")

    for group, sensors in sensor_groups.items():
        if not sensors:
            raise ValueError(f"Empty sensor group: {group}")

        if len(sensors) != len(set(sensors)):
            raise ValueError(
                f"Duplicate sensors within group: {group}"
            )

    active_groups = dict(sensor_groups)

    result = {}

    # -----------------------------------------------------
    # 1. Optional sensor configuration
    # -----------------------------------------------------

    for group, settings in optional_groups.items():

        if group in active_groups:
            raise ValueError(
                f"Optional group conflicts with required group: "
                f"{group}"
            )

        enabled = bool(settings.get("enabled", False))
        sensors = list(settings.get("sensors", []))

        result[
            f"quality_feat_{group}_configured_flag"
        ] = enabled

        if enabled:

            if not sensors:
                raise ValueError(
                    f"Enabled optional group has no sensors: {group}"
                )

            if len(sensors) != len(set(sensors)):
                raise ValueError(
                    f"Duplicate optional sensors: {group}"
                )

            active_groups[group] = sensors

        else:

            for metric in (
                "measured_fraction",
                "available_fraction",
                "reconstructed_fraction",
                "unavailable_fraction",
            ):
                result[
                    f"quality_feat_{group}_{metric}"
                ] = np.nan

    all_sensors = unique_sensors(active_groups)

    core_sensors = unique_sensors(
        {
            group: sensor_groups[group]
            for group in core_groups
        }
    )

    for sensor in required_sensors:
        if sensor not in core_sensors:
            raise ValueError(
                f"Required sensor is not a core sensor: {sensor}"
            )

    # -----------------------------------------------------
    # 2. Sensor-level quality
    # -----------------------------------------------------

    sensor_quality = {}

    for sensor in all_sensors:

        quality = get_sensor_quality(
            df,
            sensor=sensor,
            mode=mode,
        )

        sensor_quality[sensor] = quality

        for metric, mask in quality.items():

            result[
                f"quality_feat_{sensor}_{metric}_flag"
            ] = mask

    # -----------------------------------------------------
    # 3. Subsystem-level quality
    # -----------------------------------------------------

    def count_metric(sensors, metric):

        values = np.zeros(len(df), dtype=np.int16)

        for sensor in sensors:
            values += sensor_quality[sensor][metric].to_numpy(
                dtype=np.int16
            )

        return pd.Series(values, index=df.index)

    for group, sensors in active_groups.items():

        result[
            f"quality_feat_{group}_configured_flag"
        ] = True

        for metric in (
            "measured",
            "available",
            "reconstructed",
            "unavailable",
        ):

            count = count_metric(sensors, metric)

            result[
                f"quality_feat_{group}_{metric}_fraction"
            ] = count / len(sensors)

    # -----------------------------------------------------
    # 4. Aggregate sensor quality
    # -----------------------------------------------------

    for group_name, sensors in (
        ("core", core_sensors),
        ("all_sensors", all_sensors),
    ):

        result[
            f"quality_feat_{group_name}_sensor_count"
        ] = len(sensors)

        for metric in (
            "measured",
            "available",
            "reconstructed",
            "unavailable",
        ):

            count = count_metric(sensors, metric)

            result[
                f"quality_feat_{group_name}_{metric}_count"
            ] = count

            result[
                f"quality_feat_{group_name}_{metric}_fraction"
            ] = count / len(sensors)

    core_available = result[
        "quality_feat_core_available_fraction"
    ]

    result["quality_feat_core_coverage_eligible_flag"] = (
        core_available.ge(minimum_core_coverage)
    )

    result["quality_feat_any_sensor_reconstructed_flag"] = (
        result[
            "quality_feat_all_sensors_reconstructed_count"
        ].gt(0)
    )

    result["quality_feat_core_complete_flag"] = (
        core_available.eq(1.0)
    )

    # -----------------------------------------------------
    # 5. Vision quality
    # -----------------------------------------------------

    if vision_enabled:

        require_columns(
            df,
            [
                vision_availability_column,
                vision_detection_count_column,
            ],
        )

        vision_available = boolean_mask(
            df[vision_availability_column],
            df.index,
            vision_availability_column,
        )

        detections = finite_numeric(
            df[vision_detection_count_column]
        )

        valid_count = (
            detections.notna()
            & detections.ge(0)
            & detections.mod(1).eq(0)
        )

        known_available = (
            vision_available.eq(True).fillna(False)
        )

        if (known_available & ~valid_count).any():
            raise ValueError(
                "Available vision observation has invalid count."
            )

        known_unavailable = (
            vision_available.eq(False).fillna(False)
        )

        if (known_unavailable & detections.notna()).any():
            raise ValueError(
                "Unavailable vision observation contains count."
            )

        product_present = pd.Series(
            pd.NA,
            index=df.index,
            dtype="boolean",
        )

        product_present.loc[known_available] = (
            detections.loc[known_available].gt(0)
        )

        result[
            "quality_feat_vision_available_flag"
        ] = vision_available

        result[
            "quality_feat_vision_product_present_flag"
        ] = product_present

        result[
            "quality_feat_vision_distance_applicable_flag"
        ] = product_present.copy()

        result[
            "quality_feat_vision_valid_empty_flag"
        ] = known_available & detections.eq(0)

    else:

        vision_available = pd.Series(
            pd.NA,
            index=df.index,
            dtype="boolean",
        )

        for name in (
            "available_flag",
            "product_present_flag",
            "distance_applicable_flag",
            "valid_empty_flag",
        ):
            result[
                f"quality_feat_vision_{name}"
            ] = vision_available.copy()

    result[
        "quality_feat_vision_configured_flag"
    ] = bool(vision_enabled)

    # -----------------------------------------------------
    # 6. Temporal completeness
    # -----------------------------------------------------

    temporal = calculate_temporal_completeness(
        df,
        timestamp_column=timestamp_column,
        segment_column=segment_column,
        sampling_interval_seconds=sampling_interval_seconds,
        window_seconds=window_seconds,
    )

    for column in temporal.columns:
        result[column] = temporal[column]

    # -----------------------------------------------------
    # 7. Required sensor eligibility
    # -----------------------------------------------------

    required_available = pd.Series(
        True,
        index=df.index,
        dtype=bool,
    )

    for sensor in required_sensors:

        required_available &= sensor_quality[
            sensor
        ]["available"]

    result[
        "quality_feat_required_sensors_available_flag"
    ] = required_available

    model_eligible = (
        required_available
        & core_available.ge(minimum_core_coverage)
    )

    if require_vision:

        if not vision_enabled:
            raise ValueError(
                "Vision is required but disabled."
            )

        model_eligible &= (
            vision_available.eq(True).fillna(False)
        )

    if require_complete_temporal_window:

        window_label = (
            f"{float(required_temporal_window_seconds):g}s"
        )

        column = (
            f"quality_feat_window_{window_label}_complete_flag"
        )

        if column not in temporal.columns:
            raise ValueError(
                "Required temporal window was not configured."
            )

        model_eligible &= temporal[column]

    result[
        "quality_feat_model_input_eligible_flag"
    ] = model_eligible.astype(bool)

    # -----------------------------------------------------
    # 8. Analytical feature quality
    # -----------------------------------------------------

    if analytical_feature_columns is not None:

        analytical = calculate_analytical_quality(
            df,
            feature_columns=analytical_feature_columns,
            applicability_masks=applicability_masks,
            reconstruction_masks=reconstruction_masks,
            coverage_masks=coverage_masks,
            mode=mode,
        )

        for column in analytical.columns:
            result[column] = analytical[column]

    elif any(
        mapping is not None
        for mapping in (
            applicability_masks,
            reconstruction_masks,
            coverage_masks,
        )
    ):
        raise ValueError(
            "Analytical masks require analytical feature columns."
        )

    result["quality_feat_mode"] = mode

    # -----------------------------------------------------
    # 9. Output validation
    # -----------------------------------------------------

    quality_df = pd.DataFrame(
        result,
        index=df.index,
    )

    collisions = set(df.columns).intersection(
        quality_df.columns
    )

    if collisions:
        raise ValueError(
            f"Quality feature columns already exist: "
            f"{sorted(collisions)}"
        )

    output = pd.concat(
        [df, quality_df],
        axis=1,
    )

    validate_feature_output(
        df,
        output,
        list(quality_df.columns),
    )

    return output


def summarize_quality_features(df):
    """
    Generate descriptive statistics for quality features.
    """

    columns = [
        column
        for column in df.columns
        if column.startswith("quality_feat_")
        and column != "quality_feat_mode"
    ]

    records = []

    for column in columns:

        values = finite_numeric(df[column])
        valid = values.dropna()

        records.append(
            {
                "feature": column,
                "total_rows": len(df),
                "available_rows": len(valid),
                "missing_rows": int(values.isna().sum()),
                "coverage_pct": 100.0 * values.notna().mean(),
                "mean": valid.mean(),
                "std": valid.std(),
                "minimum": valid.min(),
                "q01": valid.quantile(0.01),
                "q25": valid.quantile(0.25),
                "median": valid.median(),
                "q75": valid.quantile(0.75),
                "q99": valid.quantile(0.99),
                "maximum": valid.max(),
                "unique_values": valid.nunique(),
            }
        )

    return pd.DataFrame(records)