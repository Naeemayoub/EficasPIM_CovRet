
"""
Multiscale rolling temporal feature engineering.

PIM_CovRet predictive maintenance framework.

Design constraints:
- Trailing windows only.
- No cross-segment calculations.
- No crossing timestamp discontinuities.
- Full temporal windows required.
- Missing observations remain missing.
- Causal mode uses measured valid candidates.
- Offline reconstruction provenance is retained.
"""

import math

import numpy as np
import pandas as pd

from .feature_utils import (
    require_columns,
    finite_numeric,
    get_sensor_values,
    safe_divide,
    validate_temporal_input,
    validate_feature_output
)

from .vision_features import (
    generate_vision_features,
    VISION_FEATURE_COLUMNS
)


SUPPORTED_STATISTICS = {
    "mean",
    "std",
    "minimum",
    "maximum",
    "median",
    "range",
    "q95",
    "slope"
}


DEFAULT_SIGNAL_STATISTICS = {

    "motor_speed_abs": [
        "mean", "std", "minimum",
        "maximum", "median", "slope"
    ],

    "motor_current": [
        "mean", "std", "maximum",
        "median", "slope"
    ],

    "motor_voltage": [
        "mean", "std"
    ],

    "motor_frequency": [
        "mean", "std"
    ],

    "motor_ui_proxy": [
        "mean", "std", "maximum"
    ],

    "encoder_speed_abs": [
        "mean", "std",
        "minimum", "maximum"
    ],

    "transmission_ratio": [
        "median", "std"
    ],

    "belt_tension": [
        "mean", "std", "minimum",
        "maximum", "median",
        "range", "slope"
    ],

    "vibration_fatigue": [
        "mean", "std", "median",
        "maximum", "q95"
    ],

    "vibration_impact": [
        "mean", "std", "median",
        "maximum", "q95"
    ],

    "temperature_internal": [
        "mean", "std", "slope"
    ],

    "temperature_external": [
        "mean", "slope"
    ],

    "temperature_vibration_sensor": [
        "mean", "slope"
    ],

    "temperature_difference": [
        "mean", "std", "slope"
    ]
}


DEFAULT_CORRELATION_PAIRS = [

    ("motor_speed_abs", "encoder_speed_abs"),

    ("motor_speed_abs", "motor_current"),

    ("motor_current", "belt_tension"),

    ("motor_speed_abs", "vibration_fatigue"),

    ("motor_speed_abs", "vibration_impact"),

    ("belt_tension", "vibration_impact"),

    ("vision_detection_count", "motor_current")
]


BASE_SENSOR_COLUMNS = {

    "motor_speed_abs": "motor_speed_rpm",

    "motor_current": "motor_current_a",

    "motor_voltage": "motor_voltage_v",

    "motor_frequency": "motor_frequency_hz",

    "encoder_speed_abs": "encoder_rpm",

    "belt_tension": "belt_tension_n",

    "vibration_fatigue": "vibration_fatigue_m_s",

    "vibration_impact": "vibration_impact_m_s2",

    "temperature_internal": "temperature_internal_c",

    "temperature_external": "temperature_external_c",

    "temperature_vibration_sensor":
        "temperature_vibration_sensor_c"
}


VISION_ROLLING_NAMES = [

    "presence_fraction",

    "mean_detection_count",

    "maximum_detection_count",

    "whitebox_presence_fraction",

    "greenbox_presence_fraction",

    "onset_count",

    "disappearance_count",

    "conditional_mean_distance_mm"
]


def validate_rolling_parameters(
    window_seconds,
    sampling_interval_seconds,
    minimum_coverage_fraction
):

    interval = float(
        sampling_interval_seconds
    )

    if (
        not np.isfinite(interval)
        or interval <= 0
    ):

        raise ValueError(
            "Sampling interval must be positive."
        )

    if not (
        0 < minimum_coverage_fraction <= 1
    ):

        raise ValueError(
            "Coverage must be in (0, 1]."
        )

    if not window_seconds:

        raise ValueError(
            "At least one window is required."
        )

    windows = {}

    for duration in window_seconds:

        duration = float(duration)

        if (
            not np.isfinite(duration)
            or duration <= 0
        ):

            raise ValueError(
                "Window duration must be positive."
            )

        ratio = duration / interval

        if not np.isclose(
            ratio,
            round(ratio),
            rtol=0,
            atol=1e-8
        ):

            raise ValueError(
                "Window must be an integer multiple "
                "of the sampling interval."
            )

        bins = int(round(ratio))

        if bins < 2:

            raise ValueError(
                "Rolling windows require at least "
                "two observations."
            )

        label = (
            f"{duration:g}s"
            .replace(".", "p")
        )

        if label in windows:

            raise ValueError(
                "Duplicate rolling window."
            )

        windows[label] = bins

    return windows


def build_temporal_blocks(
    df,
    timestamp_column="timestamp",
    segment_column="segment_id",
    sampling_interval_seconds=1.0
):

    timestamps = validate_temporal_input(
        df,
        timestamp_column,
        segment_column
    )

    work = pd.DataFrame({

        "segment": df[segment_column],

        "timestamp": timestamps

    }, index=df.index)

    work = work.sort_values(
        ["segment", "timestamp"],
        kind="stable"
    )

    same_segment = work["segment"].eq(
        work["segment"].shift()
    )

    dt = work[
        "timestamp"
    ].diff().dt.total_seconds()

    consecutive = pd.Series(

        np.isclose(
            dt.to_numpy(),
            sampling_interval_seconds,
            rtol=0,
            atol=1e-6
        ),

        index=work.index
    )

    boundary = ~(
        same_segment & consecutive
    )

    work["block_id"] = (
        boundary.cumsum()
        .astype("int64")
    )

    work["block_position"] = (
        work.groupby(
            "block_id",
            sort=False
        ).cumcount()
    )

    return work


def get_reconstruction_flag(
    df,
    sensor,
    mode
):

    if mode == "causal":

        return pd.Series(
            False,
            index=df.index
        )

    column = f"{sensor}_imputed_flag"

    require_columns(
        df,
        [column]
    )

    flags = df[column].astype(
        "boolean"
    )

    if flags.isna().any():

        raise ValueError(
            f"Missing reconstruction provenance: "
            f"{column}"
        )

    return flags.astype(bool)


def prepare_rolling_signals(
    df,
    mode="causal",
    minimum_motor_speed_rpm=5.0,
    minimum_encoder_speed_rpm=5.0
):

    if mode not in (
        "causal",
        "offline"
    ):

        raise ValueError(
            f"Unsupported mode: {mode}"
        )

    signals = {}

    provenance = {}

    for name, sensor in (
        BASE_SENSOR_COLUMNS.items()
    ):

        values = get_sensor_values(
            df,
            sensor,
            mode
        )

        if name in (
            "motor_speed_abs",
            "encoder_speed_abs"
        ):

            values = values.abs()

        if name in (
            "motor_current",
            "motor_voltage",
            "vibration_fatigue",
            "vibration_impact"
        ):

            values = values.where(
                values.ge(0)
            )

        if name == "belt_tension":

            values = values.where(
                values.gt(0)
            )

        signals[name] = values

        provenance[name] = (
            get_reconstruction_flag(
                df,
                sensor,
                mode
            )
            & values.notna()
        )

    # Electrical UI proxy, not active power.

    signals["motor_ui_proxy"] = (

        signals["motor_voltage"]

        * signals["motor_current"]

    ).replace(
        [np.inf, -np.inf],
        np.nan
    )

    provenance["motor_ui_proxy"] = (

        provenance["motor_voltage"]

        | provenance["motor_current"]

    ) & signals["motor_ui_proxy"].notna()

    # Empirical motor-to-encoder speed ratio.
    # This is not a calibrated gearbox ratio.

    motor = signals[
        "motor_speed_abs"
    ]

    encoder = signals[
        "encoder_speed_abs"
    ]

    running_pair = (

        motor.gt(minimum_motor_speed_rpm)

        & encoder.gt(minimum_encoder_speed_rpm)
    )

    signals["transmission_ratio"] = (

        safe_divide(
            motor,
            encoder,
            minimum_absolute_denominator=(
                minimum_encoder_speed_rpm
            )
        )

        .where(running_pair)
    )

    provenance["transmission_ratio"] = (

        provenance["motor_speed_abs"]

        | provenance["encoder_speed_abs"]

    ) & signals["transmission_ratio"].notna()

    # Internal minus external temperature.

    signals["temperature_difference"] = (

        signals["temperature_internal"]

        - signals["temperature_external"]

    ).replace(
        [np.inf, -np.inf],
        np.nan
    )

    provenance["temperature_difference"] = (

        provenance["temperature_internal"]

        | provenance["temperature_external"]

    ) & signals["temperature_difference"].notna()

    return signals, provenance


def grouped_rolling(
    values,
    blocks,
    window,
    operation,
    minimum_periods=1
):

    if not values.index.equals(
        blocks.index
    ):

        raise ValueError(
            "Rolling values and blocks must "
            "have identical indexes."
        )

    rolling = values.groupby(
        blocks,
        sort=False
    ).rolling(

        window=window,

        min_periods=minimum_periods
    )

    if operation == "q95":

        result = rolling.quantile(0.95)

    elif operation == "std":

        result = rolling.std(ddof=1)

    else:

        result = getattr(
            rolling,
            operation
        )()

    return (
        result.reset_index(
            level=0,
            drop=True
        )
        .reindex(values.index)
    )


def rolling_valid_count(
    values,
    blocks,
    window
):

    return grouped_rolling(

        values.notna().astype(float),

        blocks,

        window,

        "sum"
    )


def calculate_rolling_slope(
    values,
    blocks,
    block_position,
    window,
    sampling_interval_seconds
):

    """
    OLS slope using rolling sufficient statistics.

    Missing values are excluded from all sums.

    No Python loop over individual windows.
    """

    valid = values.notna()

    t = (
        block_position.astype(float)
        * sampling_interval_seconds
    )

    # Use zero only inside masked sufficient
    # statistics, never as a sensor observation.

    m = valid.astype(float)

    x = values.fillna(0.0)

    tm = t.where(
        valid,
        0.0
    )

    def rsum(series):

        return grouped_rolling(
            series,
            blocks,
            window,
            "sum"
        )

    n = rsum(m)

    sum_t = rsum(tm)

    sum_x = rsum(x)

    sum_tt = rsum(tm * tm)

    sum_tx = rsum(tm * x)

    denominator = (

        n * sum_tt

        - sum_t * sum_t
    )

    numerator = (

        n * sum_tx

        - sum_t * sum_x
    )

    slope = (
        numerator
        / denominator.where(
            denominator.gt(0)
        )
    )

    return slope.where(
        n.ge(2)
    ).replace(
        [np.inf, -np.inf],
        np.nan
    )


def calculate_rolling_statistics(
    values,
    blocks,
    block_position,
    window,
    statistics,
    minimum_coverage_fraction=0.8,
    sampling_interval_seconds=1.0
):

    values = finite_numeric(values)

    statistics = list(statistics)

    unknown = (
        set(statistics)
        - SUPPORTED_STATISTICS
    )

    if unknown:

        raise ValueError(
            f"Unknown rolling statistics: {unknown}"
        )

    if len(statistics) != len(
        set(statistics)
    ):

        raise ValueError(
            "Duplicate rolling statistics."
        )

    full_window = (
        block_position.ge(window - 1)
    )

    valid_count = rolling_valid_count(
        values,
        blocks,
        window
    )

    coverage = (
        valid_count / window
    ).where(full_window)

    required = math.ceil(
        window
        * minimum_coverage_fraction
        - 1e-12
    )

    eligible = (

        full_window

        & valid_count.ge(required)
    )

    output = {}

    cache = {}

    def calculate(operation):

        if operation not in cache:

            cache[operation] = (
                grouped_rolling(
                    values,
                    blocks,
                    window,
                    operation
                )
            )

        return cache[operation]

    for statistic in statistics:

        if statistic == "minimum":

            result = calculate("min")

        elif statistic == "maximum":

            result = calculate("max")

        elif statistic == "range":

            result = (

                calculate("max")

                - calculate("min")
            )

        elif statistic == "slope":

            result = calculate_rolling_slope(

                values,

                blocks,

                block_position,

                window,

                sampling_interval_seconds
            )

        else:

            result = calculate(
                statistic
            )

        output[statistic] = (
            result.where(eligible)
            .replace(
                [np.inf, -np.inf],
                np.nan
            )
        )

    return output, coverage, eligible


def calculate_rolling_correlation(
    x,
    y,
    blocks,
    block_position,
    window,
    minimum_coverage_fraction=0.8
):

    x = finite_numeric(x)

    y = finite_numeric(y)

    paired = (

        x.notna()

        & y.notna()
    )

    x = x.where(paired)

    y = y.where(paired)

    pair_count = grouped_rolling(

        paired.astype(float),

        blocks,

        window,

        "sum"
    )

    full_window = (
        block_position.ge(window - 1)
    )

    required = max(

        2,

        math.ceil(
            window
            * minimum_coverage_fraction
            - 1e-12
        )
    )

    eligible = (

        full_window

        & pair_count.ge(required)
    )

    # Calculate correlation independently for
    # each continuous temporal block.

    correlation = pd.Series(

        np.nan,

        index=x.index,

        dtype=float
    )

    for _, group in x.groupby(
        blocks,
        sort=False
    ):

        index = group.index

        gx = x.loc[index]

        gy = y.loc[index]

        rx = gx.rolling(
            window,
            min_periods=2
        )

        ry = gy.rolling(
            window,
            min_periods=2
        )

        values = rx.corr(gy)

        nonconstant = (

            rx.max().gt(rx.min())

            & ry.max().gt(ry.min())
        )

        values = values.where(
            nonconstant
        )

        correlation.loc[index] = values

    correlation = correlation.where(
        eligible
    )

    # Reject numerical excursions beyond
    # a small floating-point tolerance.

    correlation = correlation.where(
        correlation.abs().le(1.000001)
    ).clip(-1, 1)

    coverage = (
        pair_count / window
    ).where(full_window)

    return correlation, coverage


def calculate_window_reconstruction(
    flags,
    blocks,
    block_position,
    window
):

    count = grouped_rolling(

        flags.astype(float),

        blocks,

        window,

        "sum"
    )

    full_window = (
        block_position.ge(window - 1)
    )

    return (
        count.where(full_window)
    )


def calculate_vision_rolling_features(
    vision,
    blocks,
    block_position,
    window,
    minimum_coverage_fraction=0.8,
    minimum_positive_observations=3,
    minimum_positive_distance_coverage=0.8
):

    output = {}

    quality = {}

    full_window = (
        block_position.ge(window - 1)
    )

    required = math.ceil(

        window

        * minimum_coverage_fraction

        - 1e-12
    )

    presence = finite_numeric(

        vision["vis_feat_product_presence"]
    )

    count = finite_numeric(

        vision["vis_feat_detection_count"]
    )

    def rsum(values):

        return grouped_rolling(

            values,

            blocks,

            window,

            "sum"
        )

    def rmean(values):

        return grouped_rolling(

            values,

            blocks,

            window,

            "mean"
        )

    valid_count = rolling_valid_count(

        presence,

        blocks,

        window
    )

    eligible = (

        full_window

        & valid_count.ge(required)
    )

    quality["coverage"] = (

        valid_count / window

    ).where(full_window)

    output["presence_fraction"] = (

        rmean(presence)

        .where(eligible)
    )

    output["mean_detection_count"] = (

        rmean(count)

        .where(eligible)
    )

    output["maximum_detection_count"] = (

        grouped_rolling(

            count,

            blocks,

            window,

            "max"
        )

        .where(eligible)
    )

    # Class-specific presence fractions.
    # Invalid class observations are excluded.

    for name in (
        "whitebox",
        "greenbox"
    ):

        class_count = finite_numeric(

            vision[
                f"vis_feat_{name}_count"
            ]
        )

        class_presence = (

            class_count.gt(0)

            .astype(float)

            .where(class_count.notna())
        )

        class_valid_count = (
            rolling_valid_count(

                class_presence,

                blocks,

                window
            )
        )

        class_eligible = (

            full_window

            & class_valid_count.ge(required)
        )

        output[
            f"{name}_presence_fraction"
        ] = rmean(
            class_presence
        ).where(
            class_eligible
        )

        quality[
            f"{name}_coverage"
        ] = (

            class_valid_count / window

        ).where(full_window)

    # Detection transitions within the window.
    #
    # The first bin's transition is excluded
    # because its preceding observation lies
    # outside the window.

    pair_window = window - 1

    required_pairs = math.ceil(

        pair_window

        * minimum_coverage_fraction

        - 1e-12
    )

    onset = finite_numeric(

        vision[
            "vis_feat_detection_onset_flag"
        ]
    )

    disappearance = finite_numeric(

        vision[
            "vis_feat_detection_disappearance_flag"
        ]
    )

    valid_pair = (

        onset.notna()

        & disappearance.notna()
    )

    pair_count = grouped_rolling(

        valid_pair.astype(float),

        blocks,

        pair_window,

        "sum"
    )

    pair_eligible = (

        full_window

        & pair_count.ge(required_pairs)
    )

    quality["temporal_pair_coverage"] = (

        pair_count / pair_window

    ).where(full_window)

    output["onset_count"] = (

        grouped_rolling(

            onset,

            blocks,

            pair_window,

            "sum"
        )

        .where(pair_eligible)
    )

    output["disappearance_count"] = (

        grouped_rolling(

            disappearance,

            blocks,

            pair_window,

            "sum"
        )

        .where(pair_eligible)
    )

    # Conditional distance statistics.

    positive = presence.eq(1)

    positive_count = rsum(
        positive.astype(float)
    )

    distance = finite_numeric(

        vision[
            "vis_feat_mean_distance_mm"
        ]

    ).where(positive)

    distance_count = (
        rolling_valid_count(

            distance,

            blocks,

            window
        )
    )

    distance_coverage = safe_divide(

        distance_count,

        positive_count,

        minimum_absolute_denominator=1.0
    )

    distance_eligible = (

        eligible

        & distance_count.ge(
            minimum_positive_observations
        )

        & distance_coverage.ge(
            minimum_positive_distance_coverage
        )
    )

    output[
        "conditional_mean_distance_mm"
    ] = rmean(
        distance
    ).where(
        distance_eligible
    )

    quality[
        "positive_observation_count"
    ] = positive_count.where(
        full_window
    )

    quality[
        "positive_distance_support"
    ] = distance_count.where(
        full_window
    )

    quality[
        "positive_distance_coverage"
    ] = distance_coverage.where(
        full_window
    )

    return output, quality


def generate_rolling_features(
    df,
    mode="causal",
    window_seconds=(10, 30, 60, 300),
    minimum_coverage_fraction=0.8,
    sampling_interval_seconds=1.0,
    timestamp_column="timestamp",
    segment_column="segment_id",
    signal_statistics=None,
    correlation_pairs=None,
    calculate_cross_sensor_correlations=True,
    minimum_positive_vision_observations=3,
    minimum_positive_distance_coverage=0.8,
    minimum_motor_speed_rpm=5.0,
    minimum_encoder_speed_rpm=5.0,
    include_vision=True
):

    if mode not in (
        "causal",
        "offline"
    ):

        raise ValueError(
            f"Unsupported mode: {mode}"
        )

    if (
        minimum_positive_vision_observations < 1

        or int(
            minimum_positive_vision_observations
        ) != minimum_positive_vision_observations
    ):

        raise ValueError(
            "Minimum positive support must be "
            "a positive integer."
        )

    if not (
        0 < minimum_positive_distance_coverage <= 1
    ):

        raise ValueError(
            "Invalid conditional distance coverage."
        )

    for threshold in (

        minimum_motor_speed_rpm,

        minimum_encoder_speed_rpm
    ):

        if (
            not np.isfinite(threshold)

            or threshold <= 0
        ):

            raise ValueError(
                "Speed thresholds must be positive."
            )

    windows = validate_rolling_parameters(

        window_seconds,

        sampling_interval_seconds,

        minimum_coverage_fraction
    )

    if signal_statistics is None:

        signal_statistics = (
            DEFAULT_SIGNAL_STATISTICS
        )

    if correlation_pairs is None:

        correlation_pairs = (
            DEFAULT_CORRELATION_PAIRS
        )

    temporal = build_temporal_blocks(

        df,

        timestamp_column,

        segment_column,

        sampling_interval_seconds
    )

    ordered = df.loc[
        temporal.index
    ]

    blocks = temporal[
        "block_id"
    ]

    positions = temporal[
        "block_position"
    ]

    signals, provenance = (
        prepare_rolling_signals(

            ordered,

            mode,

            minimum_motor_speed_rpm,

            minimum_encoder_speed_rpm
        )
    )

    unknown_signals = (

        set(signal_statistics)

        - set(signals)
    )

    if unknown_signals:

        raise ValueError(
            f"Unknown rolling signals: "
            f"{unknown_signals}"
        )

    if include_vision:

        # Regenerate visual features from original
        # synchronized vision observations.
        #
        # This avoids relying on unverified
        # pre-existing derived vision columns.

        vision_input = ordered.drop(

            columns=[

                column

                for column in ordered.columns

                if column.startswith(
                    "vis_feat_"
                )
            ]
        )

        vision = generate_vision_features(

            vision_input,

            mode=mode,

            timestamp_column=timestamp_column,

            segment_column=segment_column,

            sampling_interval_seconds=(
                sampling_interval_seconds
            )
        )

        signals["vision_detection_count"] = (
            finite_numeric(

                vision[
                    "vis_feat_detection_count"
                ]
            )
        )

        provenance["vision_detection_count"] = (
            pd.Series(
                False,
                index=ordered.index
            )
        )

    else:

        vision = None

    analytical = {}

    quality = {}

    for label, window in windows.items():

        full_window = positions.ge(
            window - 1
        )

        quality[
            f"roll_q_full_window_{label}"
        ] = full_window

        reconstruction_dependencies = []

        # -----------------------------------------
        # 1. Physical sensor rolling statistics
        # -----------------------------------------

        for signal, statistics in (
            signal_statistics.items()
        ):

            values = signals[signal]

            results, coverage, eligible = (
                calculate_rolling_statistics(

                    values,

                    blocks,

                    positions,

                    window,

                    statistics,

                    minimum_coverage_fraction,

                    sampling_interval_seconds
                )
            )

            for statistic, series in (
                results.items()
            ):

                name = (
                    f"roll_feat_{signal}_"
                    f"{statistic}_{label}"
                )

                analytical[name] = series

            quality[
                f"roll_q_{signal}_coverage_{label}"
            ] = coverage

            reconstructed_count = (
                calculate_window_reconstruction(

                    provenance[signal],

                    blocks,

                    positions,

                    window
                )
            )

            quality[
                f"roll_q_{signal}_"
                f"reconstructed_bins_{label}"
            ] = reconstructed_count

            any_stat_available = (
                pd.DataFrame(results)
                .notna()
                .any(axis=1)
            )

            reconstruction_dependencies.append(

                reconstructed_count.gt(0)

                & any_stat_available
            )

        # -----------------------------------------
        # 2. Cross-sensor correlations
        # -----------------------------------------

        if calculate_cross_sensor_correlations:

            used_pairs = set()

            for pair in correlation_pairs:

                if len(pair) != 2:

                    raise ValueError(
                        "Correlation pairs require "
                        "two signal names."
                    )

                first, second = pair

                if first == second:

                    raise ValueError(
                        "Self-correlation is redundant."
                    )

                canonical_pair = tuple(
                    sorted(pair)
                )

                if canonical_pair in used_pairs:

                    raise ValueError(
                        "Duplicate correlation pair."
                    )

                used_pairs.add(
                    canonical_pair
                )

                if (
                    not include_vision

                    and "vision_detection_count"
                    in pair
                ):

                    continue

                if (
                    first not in signals

                    or second not in signals
                ):

                    raise ValueError(
                        f"Unknown correlation pair: "
                        f"{pair}"
                    )

                correlation, coverage = (
                    calculate_rolling_correlation(

                        signals[first],

                        signals[second],

                        blocks,

                        positions,

                        window,

                        minimum_coverage_fraction
                    )
                )

                pair_name = (
                    f"{first}__{second}"
                )

                analytical[
                    f"roll_feat_corr_"
                    f"{pair_name}_{label}"
                ] = correlation

                quality[
                    f"roll_q_corr_"
                    f"{pair_name}_coverage_{label}"
                ] = coverage

                paired_valid = (

                    signals[first].notna()

                    & signals[second].notna()
                )

                paired_reconstructed = (

                    provenance[first]

                    | provenance[second]

                ) & paired_valid

                reconstructed_count = (
                    calculate_window_reconstruction(

                        paired_reconstructed,

                        blocks,

                        positions,

                        window
                    )
                )

                quality[
                    f"roll_q_corr_{pair_name}_"
                    f"reconstructed_bins_{label}"
                ] = reconstructed_count

                reconstruction_dependencies.append(

                    reconstructed_count.gt(0)

                    & correlation.notna()
                )

        # -----------------------------------------
        # 3. Specialized visual temporal features
        # -----------------------------------------

        if include_vision:

            vision_results, vision_quality = (
                calculate_vision_rolling_features(

                    vision,

                    blocks,

                    positions,

                    window,

                    minimum_coverage_fraction,

                    minimum_positive_vision_observations,

                    minimum_positive_distance_coverage
                )
            )

            for name, series in (
                vision_results.items()
            ):

                analytical[
                    f"roll_feat_vision_{name}_{label}"
                ] = series

            for name, series in (
                vision_quality.items()
            ):

                quality[
                    f"roll_q_vision_{name}_{label}"
                ] = series

        # -----------------------------------------
        # 4. Window-level reconstruction dependency
        # -----------------------------------------

        if reconstruction_dependencies:

            any_reconstruction = (
                pd.concat(

                    reconstruction_dependencies,

                    axis=1

                ).any(axis=1)
            )

        else:

            any_reconstruction = pd.Series(

                False,

                index=ordered.index
            )

        quality[
            f"roll_q_uses_reconstruction_{label}"
        ] = any_reconstruction

    # ---------------------------------------------
    # 5. Overall feature availability
    # ---------------------------------------------

    analytical_frame = pd.DataFrame(

        analytical,

        index=ordered.index
    )

    if analytical_frame.shape[1] == 0:

        raise ValueError(
            "No rolling analytical features generated."
        )

    quality["roll_q_feature_availability"] = (

        analytical_frame.notna()

        .mean(axis=1)
    )

    reconstruction_columns = [

        f"roll_q_uses_reconstruction_{label}"

        for label in windows
    ]

    quality["roll_q_uses_offline_reconstruction"] = (

        pd.DataFrame(quality)[
            reconstruction_columns
        ]

        .any(axis=1)
    )

    quality["roll_q_mode"] = mode

    quality_frame = pd.DataFrame(

        quality,

        index=ordered.index
    )

    new_features = pd.concat(

        [
            analytical_frame,

            quality_frame
        ],

        axis=1
    ).reindex(
        df.index
    )

    collisions = (
        set(df.columns)
        & set(new_features.columns)
    )

    if collisions:

        raise ValueError(
            f"Rolling columns already exist: "
            f"{sorted(collisions)}"
        )

    result = pd.concat(

        [
            df,

            new_features
        ],

        axis=1
    )

    validate_feature_output(

        original=df,

        featured=result,

        feature_columns=list(
            new_features.columns
        )
    )

    return result


def get_rolling_feature_columns(df):

    return [

        column

        for column in df.columns

        if column.startswith(
            "roll_feat_"
        )
    ]


def get_rolling_quality_columns(df):

    return [

        column

        for column in df.columns

        if column.startswith(
            "roll_q_"
        )
    ]


def summarize_rolling_features(df):

    columns = get_rolling_feature_columns(
        df
    )

    records = []

    for column in columns:

        values = finite_numeric(
            df[column]
        )

        valid = values.dropna()

        records.append({

            "feature": column,

            "window": column.rsplit(
                "_",
                1
            )[-1],

            "total_rows": len(df),

            "available_rows": len(valid),

            "missing_rows": (
                len(df) - len(valid)
            ),

            "coverage_pct": (
                100 * len(valid) / len(df)
                if len(df)
                else np.nan
            ),

            "mean": valid.mean(),

            "std": valid.std(),

            "minimum": valid.min(),

            "q01": valid.quantile(0.01),

            "q25": valid.quantile(0.25),

            "median": valid.median(),

            "q75": valid.quantile(0.75),

            "q95": valid.quantile(0.95),

            "q99": valid.quantile(0.99),

            "maximum": valid.max(),

            "unique_values": valid.nunique()
        })

    return pd.DataFrame(records)