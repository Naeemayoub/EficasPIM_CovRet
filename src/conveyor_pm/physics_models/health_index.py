"""
Physics-informed health index.

Hierarchical, availability-aware residual fusion.

The resulting indicators quantify relative operational
deviations, not failure probabilities or remaining useful life.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import json

import numpy as np
import pandas as pd


SUBSYSTEMS = (
    "motor",
    "conveyor",
    "vibration",
    "thermal",
)


# ============================================================
# 1. INPUT VALIDATION
# ============================================================

def finite_numeric(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(
        series,
        errors="coerce",
    ).astype(float)

    return values.where(np.isfinite(values))


def require_columns(
    df: pd.DataFrame,
    columns: list[str],
) -> None:

    missing = sorted(set(columns) - set(df.columns))

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )


def resolve_channel_columns(
    df: pd.DataFrame,
    channel: str,
) -> tuple[str, str]:
    """
    Resolve explicitly supported Part 5.9 naming conventions.

    No fuzzy matching or automatic substitution of scores
    for raw residuals is permitted.
    """

    candidates = [
        (
            f"residual_input_{channel}",
            f"residual_context_speed_{channel}",
        ),
        (
            f"phys_norm_{channel}_residual",
            f"phys_norm_{channel}_context_speed_rpm",
        ),
        (
            f"phys_norm_{channel}_residual",
            f"phys_norm_{channel}_context_speed",
        ),
    ]

    for residual, speed in candidates:
        if residual in df.columns and speed in df.columns:
            return residual, speed

    raise ValueError(
        f"Cannot resolve residual and speed columns "
        f"for channel '{channel}'. "
        f"Expected one of: {candidates}"
    )


def prepare_health_index_data(
    df: pd.DataFrame,
    config: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    columns = config["columns"]

    metadata = [
        columns["timestamp"],
        columns["availability_timestamp"],
        columns["segment"],
        columns["date"],
        columns["partition"],
    ]

    require_columns(df, metadata)

    data = df[metadata].copy()

    data.columns = [
        "timestamp",
        "data_available_timestamp",
        "segment_id",
        "acquisition_date",
        "reference_partition",
    ]

    for col in [
        "timestamp",
        "data_available_timestamp",
    ]:
        data[col] = pd.to_datetime(
            data[col],
            utc=True,
            errors="raise",
        )

    if data.isna().any().any():
        raise ValueError(
            "Missing canonical metadata."
        )

    data["acquisition_date"] = pd.to_datetime(
        data["acquisition_date"],
        errors="raise",
    ).dt.strftime("%Y-%m-%d")

    if data.duplicated(
        ["segment_id", "timestamp"]
    ).any():
        raise ValueError("Duplicate observation keys.")

    interval = float(
        config["temporal"]["sampling_interval_seconds"]
    )

    delay = (
        data["data_available_timestamp"]
        - data["timestamp"]
    ).dt.total_seconds()

    if not np.allclose(
        delay.to_numpy(),
        interval,
        rtol=0,
        atol=1e-6,
    ):
        raise ValueError(
            "Invalid observation availability timestamps."
        )

    valid_partitions = {
        "train",
        "calibration",
        "evaluation",
    }

    if set(data["reference_partition"]) != valid_partitions:
        raise ValueError("Unexpected reference partitions.")

    date_partition_counts = (
        data.groupby("acquisition_date")
        ["reference_partition"]
        .nunique()
    )

    if date_partition_counts.gt(1).any():
        raise ValueError(
            "Acquisition dates cross reference partitions."
        )

    segment_partition_counts = (
        data.groupby("segment_id")
        ["reference_partition"]
        .nunique()
    )

    if segment_partition_counts.gt(1).any():
        raise ValueError(
            "Acquisition segments cross partitions."
        )

    registry = []

    for channel, specification in config["channels"].items():

        residual_col, speed_col = resolve_channel_columns(
            df,
            channel,
        )

        residual = finite_numeric(df[residual_col])
        speed = finite_numeric(df[speed_col]).abs()

        data[f"residual_{channel}"] = residual
        data[f"speed_{channel}"] = speed

        registry.append({
            "channel": channel,
            "subsystem": specification["subsystem"],
            "direction": specification["direction"],
            "source_residual_column": residual_col,
            "source_speed_column": speed_col,
            "available_residuals": int(
                residual.notna().sum()
            ),
        })

    data = data.sort_values(
        ["segment_id", "timestamp"]
    ).reset_index(drop=True)

    return data, pd.DataFrame(registry)


# ============================================================
# 2. CHRONOLOGICAL CALIBRATION PARTITIONS
# ============================================================

def assign_calibration_stages(
    data: pd.DataFrame,
    config: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    result = data.copy()

    calibration = config["calibration"]

    n_stage_a = int(
        calibration["channel_calibration_dates"]
    )

    min_stage_b = int(
        calibration["minimum_fusion_calibration_dates"]
    )

    partition_dates = {}

    for partition in [
        "train",
        "calibration",
        "evaluation",
    ]:

        dates = sorted(
            result.loc[
                result["reference_partition"].eq(partition),
                "acquisition_date",
            ].unique()
        )

        if not dates:
            raise ValueError(
                f"Empty partition: {partition}"
            )

        partition_dates[partition] = dates

    if not (
        max(partition_dates["train"])
        < min(partition_dates["calibration"])
        and
        max(partition_dates["calibration"])
        < min(partition_dates["evaluation"])
    ):
        raise ValueError(
            "Reference partitions are not chronological."
        )

    dates = partition_dates["calibration"]

    if calibration.get("reference_design") == "training_then_calibration":
        stage_a_dates = partition_dates["train"]
        stage_b_dates = dates
        if len(stage_a_dates) < int(calibration["minimum_channel_dates"]) or len(stage_b_dates) < min_stage_b:
            raise ValueError("Insufficient reference dates.")
    elif len(dates) < n_stage_a + min_stage_b:
        raise ValueError(
            "Insufficient calibration dates."
        )

    else:
        stage_a_dates = dates[:n_stage_a]
        stage_b_dates = dates[n_stage_a:]

    result["health_calibration_stage"] = (
        result["reference_partition"].astype(str)
    )

    result.loc[
        result["acquisition_date"].isin(stage_a_dates),
        "health_calibration_stage",
    ] = "channel_calibration"

    result.loc[
        result["acquisition_date"].isin(stage_b_dates),
        "health_calibration_stage",
    ] = "fusion_calibration"

    summary = (
        result.groupby(
            "health_calibration_stage",
            observed=True,
        )
        .agg(
            observations=("timestamp", "size"),
            acquisition_dates=("acquisition_date", "nunique"),
            acquisition_segments=("segment_id", "nunique"),
            first_date=("acquisition_date", "min"),
            last_date=("acquisition_date", "max"),
        )
        .reset_index()
    )

    return result, summary


# ============================================================
# 3. EMPIRICAL TAIL REFERENCE
# ============================================================

def directional_magnitude(
    residual: np.ndarray,
    centre: float,
    direction: str,
) -> np.ndarray:

    centred = np.asarray(
        residual,
        dtype=float,
    ) - centre

    if direction == "two_sided":
        return np.abs(centred)

    if direction == "upper":
        return np.maximum(centred, 0.0)

    if direction == "lower":
        return np.maximum(-centred, 0.0)

    raise ValueError(
        f"Unsupported direction: {direction}"
    )


def empirical_tail_fraction(
    values: np.ndarray,
    sorted_reference: np.ndarray,
) -> np.ndarray:
    """
    Conservative empirical tail fraction.

    Ties are included in the exceedance count.
    """

    values = np.asarray(values, dtype=float)

    reference = np.asarray(
        sorted_reference,
        dtype=float,
    )

    if (
        reference.size == 0
        or not np.isfinite(reference).all()
        or np.any(np.diff(reference) < 0)
    ):
        raise ValueError(
            "Invalid empirical reference."
        )

    result = np.full(
        values.shape,
        np.nan,
        dtype=float,
    )

    valid = np.isfinite(values)

    positions = np.searchsorted(
        reference,
        values[valid],
        side="left",
    )

    exceedances = reference.size - positions

    result[valid] = (
        exceedances + 1.0
    ) / (
        reference.size + 1.0
    )

    return result


@dataclass
class ChannelReference:

    channel: str
    speed_band: int
    direction: str

    observations: int
    acquisition_dates: int

    centre: float

    minimum_speed: float
    maximum_speed: float

    sorted_magnitudes: list[float]


@dataclass
class FusionReference:

    configuration: str
    availability_pattern: str

    observations: int
    acquisition_dates: int

    sorted_scores: list[float]


# ============================================================
# 4. STAGE A: CHANNEL CALIBRATION
# ============================================================

def fit_channel_references(
    data: pd.DataFrame,
    config: dict,
) -> tuple[dict, pd.DataFrame]:

    calibration = config["calibration"]

    width = float(
        calibration["speed_band_width_rpm"]
    )

    minimum_rows = int(
        calibration["minimum_channel_observations"]
    )

    minimum_dates = int(
        calibration["minimum_channel_dates"]
    )

    if width <= 0:
        raise ValueError(
            "Speed band width must be positive."
        )

    stage_a = data.loc[
        data["health_calibration_stage"]
        .eq("channel_calibration")
    ].copy()

    if stage_a.empty:
        raise ValueError(
            "Empty channel calibration population."
        )

    references = {}
    records = []

    for channel, specification in config["channels"].items():

        residual_col = f"residual_{channel}"
        speed_col = f"speed_{channel}"

        frame = stage_a[
            [
                residual_col,
                speed_col,
                "acquisition_date",
            ]
        ].dropna().copy()

        frame["speed_band"] = np.floor(
            frame[speed_col] / width
        ).astype(int)

        references[channel] = {}

        for band, group in frame.groupby("speed_band"):

            n = len(group)

            n_dates = group[
                "acquisition_date"
            ].nunique()

            supported = (
                n >= minimum_rows
                and n_dates >= minimum_dates
            )

            centre = float(
                group[residual_col].median()
            )

            direction = specification["direction"]

            magnitude = directional_magnitude(
                group[residual_col].to_numpy(),
                centre,
                direction,
            )

            record = {
                "channel": channel,
                "speed_band": int(band),
                "observations": n,
                "acquisition_dates": n_dates,
                "centre": centre,
                "direction": direction,
                "minimum_speed": float(
                    group[speed_col].min()
                ),
                "maximum_speed": float(
                    group[speed_col].max()
                ),
                "supported": supported,
                "unique_magnitudes": int(
                    np.unique(magnitude).size
                ),
                "empirical_resolution": 1.0 / (n + 1),
            }

            records.append(record)

            if not supported:
                continue

            reference = ChannelReference(
                channel=channel,
                speed_band=int(band),
                direction=direction,
                observations=n,
                acquisition_dates=n_dates,
                centre=centre,
                minimum_speed=record["minimum_speed"],
                maximum_speed=record["maximum_speed"],
                sorted_magnitudes=np.sort(
                    magnitude
                ).tolist(),
            )

            references[channel][str(int(band))] = (
                asdict(reference)
            )

    return references, pd.DataFrame(records)


def transform_channel_scores(
    data: pd.DataFrame,
    references: dict,
    config: dict,
) -> pd.DataFrame:

    width = float(
        config["calibration"]["speed_band_width_rpm"]
    )

    restrict_range = bool(
        config["calibration"]
        ["restrict_to_observed_speed_range"]
    )

    output = {}

    for channel in config["channels"]:

        residual = data[
            f"residual_{channel}"
        ].to_numpy(dtype=float)

        speed = data[
            f"speed_{channel}"
        ].to_numpy(dtype=float)

        valid = (
            np.isfinite(residual)
            & np.isfinite(speed)
        )

        bands = np.floor(speed / width)

        tail = np.full(len(data), np.nan)

        band_supported = np.zeros(
            len(data),
            dtype=bool,
        )

        speed_supported = np.zeros(
            len(data),
            dtype=bool,
        )

        for band, reference in references[channel].items():

            mask = valid & (bands == int(band))

            band_supported[mask] = True

            if restrict_range:
                mask &= (
                    speed >= reference["minimum_speed"]
                ) & (
                    speed <= reference["maximum_speed"]
                )

            speed_supported[mask] = True

            if not mask.any():
                continue

            magnitude = directional_magnitude(
                residual[mask],
                reference["centre"],
                reference["direction"],
            )

            tail[mask] = empirical_tail_fraction(
                magnitude,
                np.asarray(
                    reference["sorted_magnitudes"],
                    dtype=float,
                ),
            )

        anomaly = -np.log10(tail)

        prefix = f"hi_channel_{channel}_"

        output[prefix + "tail_fraction"] = tail
        output[prefix + "score"] = anomaly
        output[prefix + "available_flag"] = np.isfinite(
            anomaly
        )
        output[prefix + "band_supported_flag"] = (
            band_supported
        )
        output[prefix + "speed_supported_flag"] = (
            speed_supported
        )

    return pd.concat(
        [
            data,
            pd.DataFrame(output, index=data.index),
        ],
        axis=1,
    )


# ============================================================
# 5. AVAILABILITY-AWARE AGGREGATION
# ============================================================

def aggregate_scores(
    values: np.ndarray,
    method: str = "rms",
    weights: np.ndarray | None = None,
    minimum_available: int = 1,
) -> np.ndarray:

    values = np.asarray(values, dtype=float)

    if values.ndim != 2:
        raise ValueError(
            "Expected a two-dimensional score matrix."
        )

    if minimum_available < 1:
        raise ValueError(
            "Minimum availability must be positive."
        )

    available = np.isfinite(values)

    if np.any(values[available] < 0):
        raise ValueError(
            "Anomaly scores must be nonnegative."
        )

    if weights is None:
        weights = np.ones(values.shape[1])

    weights = np.asarray(weights, dtype=float)

    if (
        weights.shape != (values.shape[1],)
        or not np.isfinite(weights).all()
        or np.any(weights <= 0)
    ):
        raise ValueError("Invalid aggregation weights.")

    effective_weights = (
        available * weights[None, :]
    )

    denominator = effective_weights.sum(axis=1)

    clean = np.where(
        available,
        values,
        0.0,
    )

    result = np.full(
        values.shape[0],
        np.nan,
    )

    eligible = (
        available.sum(axis=1) >= minimum_available
    ) & (
        denominator > 0
    )

    if method == "rms":

        numerator = (
            effective_weights * clean ** 2
        ).sum(axis=1)

        result[eligible] = np.sqrt(
            numerator[eligible]
            / denominator[eligible]
        )

    elif method == "mean":

        numerator = (
            effective_weights * clean
        ).sum(axis=1)

        result[eligible] = (
            numerator[eligible]
            / denominator[eligible]
        )

    elif method == "max":

        # Maximum aggregation is intentionally unweighted.
        result[eligible] = np.max(
            np.where(
                available[eligible],
                values[eligible],
                -np.inf,
            ),
            axis=1,
        )

    else:
        raise ValueError(
            f"Unknown aggregation method: {method}"
        )

    return result


def configuration_channels(
    config: dict,
    specification: dict,
) -> list[str]:

    channels = list(config["channels"])

    if not specification["include_fatigue"] and "vibration_fatigue" in channels:
        channels.remove("vibration_fatigue")

    return channels


def availability_pattern(
    matrix: np.ndarray,
) -> np.ndarray:
    """
    Encode exact channel availability as a bit mask.

    The channel ordering is stored in the model configuration.
    """

    matrix = np.asarray(matrix, dtype=float)

    available = np.isfinite(matrix)

    if matrix.shape[1] > 62:
        raise ValueError(
            "Too many channels for integer bit mask."
        )

    powers = 2 ** np.arange(
        matrix.shape[1],
        dtype=np.int64,
    )

    codes = (
        available.astype(np.int64)
        * powers[None, :]
    ).sum(axis=1)

    return codes.astype(str)


def fuse_configuration(
    data: pd.DataFrame,
    name: str,
    specification: dict,
    config: dict,
) -> pd.DataFrame:

    channels = configuration_channels(
        config,
        specification,
    )

    prefix = f"phys_{name}_"

    result = pd.DataFrame(index=data.index)

    channel_matrix = data[
        [
            f"hi_channel_{channel}_score"
            for channel in channels
        ]
    ].to_numpy(dtype=float)

    result[prefix + "channel_pattern"] = (
        availability_pattern(channel_matrix)
    )

    result[prefix + "available_channel_count"] = (
        np.isfinite(channel_matrix).sum(axis=1)
    )

    subsystem_scores = []

    for subsystem in SUBSYSTEMS:

        members = [
            channel
            for channel in channels
            if config["channels"][channel]["subsystem"]
            == subsystem
        ]

        if not members:
            raise ValueError(
                f"No channels for subsystem {subsystem}"
            )

        matrix = data[
            [
                f"hi_channel_{channel}_score"
                for channel in members
            ]
        ].to_numpy(dtype=float)

        # Keep subsystem RMS fixed for all system-level
        # aggregation ablations.
        score = aggregate_scores(
            matrix,
            method="rms",
            minimum_available=1,
        )

        result[
            prefix + f"{subsystem}_score"
        ] = score

        result[
            prefix + f"{subsystem}_available_flag"
        ] = np.isfinite(score)

        subsystem_scores.append(score)

    matrix = np.column_stack(subsystem_scores)

    available = np.isfinite(matrix)

    weights = np.asarray([
        config["subsystem_weights"][subsystem]
        for subsystem in SUBSYSTEMS
    ], dtype=float)

    method = specification["aggregation"]

    minimum = int(
        specification["minimum_subsystems"]
    )

    fused = aggregate_scores(
        matrix,
        method=method,
        weights=weights,
        minimum_available=minimum,
    )

    if specification.get("require_complete_channels", False):
        fused[~np.isfinite(channel_matrix).all(axis=1)] = np.nan

    result[prefix + "subsystem_pattern"] = (
        availability_pattern(matrix)
    )

    result[prefix + "available_subsystem_count"] = (
        available.sum(axis=1)
    )

    result[prefix + "raw_anomaly_score"] = fused

    result[prefix + "raw_available_flag"] = (
        np.isfinite(fused)
    )

    # --------------------------------------------------------
    # Subsystem contribution decomposition
    # --------------------------------------------------------

    clean = np.where(
        available,
        matrix,
        0.0,
    )

    if method == "rms":
        contribution = (
            clean ** 2 * weights[None, :]
        )

    elif method == "mean":
        contribution = (
            clean * weights[None, :]
        )

    else:

        maxima = np.max(
            np.where(
                available,
                matrix,
                -np.inf,
            ),
            axis=1,
        )

        contribution = (
            available
            & (matrix == maxima[:, None])
        ).astype(float)

        contribution[maxima <= 0] = 0.0

    denominator = contribution.sum(axis=1)

    valid_contribution = (
        np.isfinite(fused)
        & (denominator > 0)
    )

    fractions = np.full_like(
        contribution,
        np.nan,
        dtype=float,
    )

    fractions[valid_contribution] = (
        contribution[valid_contribution]
        / denominator[valid_contribution, None]
    )

    fractions[~available] = np.nan

    for i, subsystem in enumerate(SUBSYSTEMS):

        result[
            prefix + f"{subsystem}_contribution"
        ] = fractions[:, i]

    dominant = np.full(
        len(data),
        None,
        dtype=object,
    )

    if valid_contribution.any():

        indices = np.argmax(
            contribution[valid_contribution],
            axis=1,
        )

        dominant[valid_contribution] = (
            np.asarray(SUBSYSTEMS)[indices]
        )

    result[prefix + "dominant_subsystem"] = dominant

    return result


def generate_raw_fusion_scores(
    data: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:

    outputs = [data]

    for name, specification in (
        config["fusion"]["configurations"].items()
    ):

        outputs.append(
            fuse_configuration(
                data,
                name,
                specification,
                config,
            )
        )

    return pd.concat(outputs, axis=1)


# ============================================================
# 6. STAGE B: FUSION CALIBRATION
# ============================================================

def fit_fusion_references(
    data: pd.DataFrame,
    config: dict,
) -> tuple[dict, pd.DataFrame]:

    minimum_rows = int(
        config["calibration"]
        ["minimum_pattern_observations"]
    )

    minimum_dates = int(
        config["calibration"]
        ["minimum_pattern_dates"]
    )

    stage_b = data.loc[
        data["health_calibration_stage"]
        .eq("fusion_calibration")
    ]

    if stage_b.empty:
        raise ValueError(
            "Empty fusion calibration population."
        )

    references = {}
    records = []

    for name in config["fusion"]["configurations"]:

        prefix = f"phys_{name}_"

        score_col = prefix + "raw_anomaly_score"
        pattern_col = prefix + "channel_pattern"

        eligible = stage_b.loc[
            stage_b[score_col].notna()
        ]

        references[name] = {}

        for pattern, group in eligible.groupby(pattern_col):

            n = len(group)

            n_dates = group[
                "acquisition_date"
            ].nunique()

            supported = (
                n >= minimum_rows
                and n_dates >= minimum_dates
            )

            scores = group[
                score_col
            ].to_numpy(dtype=float)

            records.append({
                "configuration": name,
                "availability_pattern": str(pattern),
                "observations": n,
                "acquisition_dates": n_dates,
                "supported": supported,
                "score_minimum": float(scores.min()),
                "score_median": float(np.median(scores)),
                "score_q95": float(
                    np.quantile(scores, 0.95)
                ),
                "score_q99": float(
                    np.quantile(scores, 0.99)
                ),
                "score_maximum": float(scores.max()),
                "empirical_resolution": 1.0 / (n + 1),
            })

            if not supported:
                continue

            reference = FusionReference(
                configuration=name,
                availability_pattern=str(pattern),
                observations=n,
                acquisition_dates=n_dates,
                sorted_scores=np.sort(scores).tolist(),
            )

            references[name][str(pattern)] = (
                asdict(reference)
            )

    return references, pd.DataFrame(records)


def transform_fusion_scores(
    data: pd.DataFrame,
    references: dict,
    config: dict,
) -> pd.DataFrame:

    outputs = {}

    for name in config["fusion"]["configurations"]:

        prefix = f"phys_{name}_"

        raw = data[
            prefix + "raw_anomaly_score"
        ].to_numpy(dtype=float)

        patterns = data[
            prefix + "channel_pattern"
        ].astype(str).to_numpy()

        tail = np.full(len(data), np.nan)

        for pattern, reference in references[name].items():

            mask = (
                patterns == pattern
            ) & np.isfinite(raw)

            if not mask.any():
                continue

            tail[mask] = empirical_tail_fraction(
                raw[mask],
                np.asarray(
                    reference["sorted_scores"],
                    dtype=float,
                ),
            )

        outputs[prefix + "tail_fraction"] = tail

        outputs[prefix + "calibrated_anomaly_score"] = (
            -np.log10(tail)
        )

        outputs[prefix + "condition_indicator"] = (
            100.0 * tail
        )

        outputs[prefix + "calibrated_available_flag"] = (
            np.isfinite(tail)
        )

        outputs[prefix + "unsupported_pattern_flag"] = (
            np.isfinite(raw)
            & ~np.isfinite(tail)
        )

    return pd.concat(
        [
            data,
            pd.DataFrame(outputs, index=data.index),
        ],
        axis=1,
    )


# ============================================================
# 7. CAUSAL TEMPORAL PROCESSING
# ============================================================

def temporal_blocks(
    data: pd.DataFrame,
    interval_seconds: float,
) -> pd.Series:
    """
    Reset temporal calculations at segment, partition,
    calibration-stage or timestamp discontinuities.

    Compatible with NumPy and PyArrow-backed pandas dtypes.
    """

    delta = (
        data["timestamp"]
        .diff()
        .dt.total_seconds()
    )

    boundary = (
        data["segment_id"].ne(
            data["segment_id"].shift()
        )
        | data["health_calibration_stage"].ne(
            data["health_calibration_stage"].shift()
        )
        | delta.ne(interval_seconds)
    )

    boundary = pd.Series(
        boundary.to_numpy(
            dtype=bool,
            na_value=True,
        ),
        index=data.index,
        dtype=bool,
    )

    if not boundary.empty:
        boundary.iloc[0] = True

    return boundary.astype(np.int64).cumsum()

def add_temporal_indicators(
    data: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:

    temporal = config["temporal"]

    interval = float(
        temporal["sampling_interval_seconds"]
    )

    window = int(np.ceil(
        temporal["smoothing_window_seconds"]
        / interval
    ))

    minimum_coverage = float(
        temporal["minimum_window_coverage"]
    )

    minimum_periods = int(np.ceil(
        window * minimum_coverage
    ))

    persistence = int(np.ceil(
        temporal["persistence_seconds"]
        / interval
    ))

    threshold = float(
        temporal["empirical_tail_threshold"]
    )

    if (
        window < 1
        or persistence < 1
        or not 0 < minimum_coverage <= 1
        or not 0 < threshold < 1
    ):
        raise ValueError(
            "Invalid temporal configuration."
        )

    blocks = temporal_blocks(
        data,
        interval,
    )

    outputs = {}

    for name in config["fusion"]["configurations"]:

        prefix = f"phys_{name}_"

        anomaly = data[
            prefix + "calibrated_anomaly_score"
        ]

        tail = data[
            prefix + "tail_fraction"
        ]

        # Trailing windows only.
        smoothed = anomaly.groupby(
            blocks,
            sort=False,
        ).transform(
            lambda x: x.rolling(
                window=window,
                min_periods=minimum_periods,
            ).mean()
        )

        counts = anomaly.groupby(
            blocks,
            sort=False,
        ).transform(
            lambda x: x.rolling(
                window=window,
                min_periods=1,
            ).count()
        )

        elapsed_bins = (
            data.groupby(blocks, sort=False)
            .cumcount()
            + 1
        )

        # Require full elapsed window and a currently
        # available observation.
        smoothed = smoothed.where(
            elapsed_bins.ge(window)
            & anomaly.notna()
        )

        exceedance = (
            tail.notna()
            & tail.le(threshold)
        )

        # Reset persistence on any missing or
        # non-exceeding observation.
        run_boundary = (
            blocks.ne(blocks.shift())
            | ~exceedance
        )

        run_id = pd.Series(run_boundary.to_numpy(dtype=bool, na_value=True,), index=data.index, dtype=np.int64,).cumsum()

        exceedance = pd.Series(exceedance.to_numpy(dtype=bool, na_value=False,), index=data.index, dtype=bool,)

        run_length = (exceedance.astype(np.int64).groupby(run_id, sort=False).cumsum())

        confirmed = (
            exceedance
            & run_length.ge(persistence)
        )

        outputs[prefix + "smoothed_anomaly_score"] = (
            smoothed
        )

        outputs[prefix + "smoothing_coverage"] = (
            counts / window
        ).where(elapsed_bins.ge(window))

        outputs[prefix + "tail_exceedance_flag"] = (
            exceedance
        )

        outputs[prefix + "consecutive_exceedance_bins"] = (
            run_length.astype(int)
        )

        outputs[prefix + "persistent_anomaly_flag"] = (
            confirmed
        )

    return pd.concat(
        [
            data,
            pd.DataFrame(outputs, index=data.index),
        ],
        axis=1,
    )


# ============================================================
# 8. EVENT EXTRACTION
# ============================================================

def extract_anomaly_events(
    data: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:

    records = []

    interval = float(
        config["temporal"]["sampling_interval_seconds"]
    )

    blocks = temporal_blocks(
        data,
        interval,
    )

    for name in config["fusion"]["configurations"]:

        prefix = f"phys_{name}_"

        exceedance = data[
            prefix + "tail_exceedance_flag"
        ]

        persistent = data[
            prefix + "persistent_anomaly_flag"
        ]

        event_boundary = (
            blocks.ne(blocks.shift())
            | exceedance.ne(exceedance.shift())
        )

        event_id = pd.Series(event_boundary.to_numpy(dtype=bool, na_value=True,), index=data.index, dtype=np.int64,).cumsum()

        for _, group in data.loc[
            exceedance
        ].groupby(
            event_id[exceedance],
            sort=False,
        ):

            confirmed = group.loc[
                persistent.loc[group.index]
            ]

            if confirmed.empty:
                continue

            first = group.iloc[0]
            last = group.iloc[-1]

            confirmation = confirmed.iloc[0]

            dominant = group[
                prefix + "dominant_subsystem"
            ].dropna().mode()

            records.append({
                "configuration": name,
                "segment_id": first["segment_id"],
                "acquisition_date": first["acquisition_date"],
                "reference_partition": first[
                    "reference_partition"
                ],
                "calibration_stage": first[
                    "health_calibration_stage"
                ],
                "event_start": first[
                    "data_available_timestamp"
                ],
                "confirmation_timestamp": confirmation[
                    "data_available_timestamp"
                ],
                "event_end": last[
                    "data_available_timestamp"
                ],
                "event_observations": len(group),
                "duration_seconds": len(group) * interval,
                "confirmation_delay_seconds": (
                    confirmation["data_available_timestamp"]
                    - first["data_available_timestamp"]
                ).total_seconds(),
                "maximum_anomaly_score": float(
                    group[
                        prefix + "calibrated_anomaly_score"
                    ].max()
                ),
                "minimum_tail_fraction": float(
                    group[
                        prefix + "tail_fraction"
                    ].min()
                ),
                "minimum_condition_indicator": float(
                    group[
                        prefix + "condition_indicator"
                    ].min()
                ),
                "dominant_subsystem": (
                    dominant.iloc[0]
                    if not dominant.empty
                    else None
                ),
                "verified_fault": False,
            })

    columns = [
        "configuration",
        "segment_id",
        "acquisition_date",
        "reference_partition",
        "calibration_stage",
        "event_start",
        "confirmation_timestamp",
        "event_end",
        "event_observations",
        "duration_seconds",
        "confirmation_delay_seconds",
        "maximum_anomaly_score",
        "minimum_tail_fraction",
        "minimum_condition_indicator",
        "dominant_subsystem",
        "verified_fault",
    ]

    return pd.DataFrame(
        records,
        columns=columns,
    )


# ============================================================
# 9. NUMERICAL INTEGRITY
# ============================================================

def validate_health_index(
    data: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:

    records = []

    for name, specification in (
        config["fusion"]["configurations"].items()
    ):

        prefix = f"phys_{name}_"

        raw = data[
            prefix + "raw_anomaly_score"
        ]

        tail = data[
            prefix + "tail_fraction"
        ]

        anomaly = data[
            prefix + "calibrated_anomaly_score"
        ]

        indicator = data[
            prefix + "condition_indicator"
        ]

        available = data[
            prefix + "available_subsystem_count"
        ]

        calibrated = tail.notna()

        contributions = data[
            [
                prefix + f"{subsystem}_contribution"
                for subsystem in SUBSYSTEMS
            ]
        ]

        contribution_sum = contributions.sum(
            axis=1,
            min_count=1,
        )

        contribution_valid = contribution_sum.notna()

        numeric = data[
            [
                raw.name,
                tail.name,
                anomaly.name,
                indicator.name,
                prefix + "smoothed_anomaly_score",
            ]
        ].to_numpy(dtype=float)

        expected_temporal = add_temporal_indicators(
            data[["timestamp", "segment_id", "health_calibration_stage", tail.name, anomaly.name]],
            {**config, "fusion": {"configurations": {name: specification}}},
        )
        checks = {
            "complete_channel_violations": int((raw.notna() & data[prefix + "available_channel_count"].ne(len(configuration_channels(config, specification)))).sum()) if specification.get("require_complete_channels", False) else 0,
            "persistence_mismatches": int((data[prefix + "persistent_anomaly_flag"] != expected_temporal[prefix + "persistent_anomaly_flag"]).sum()),
            "run_length_mismatches": int((data[prefix + "consecutive_exceedance_bins"] != expected_temporal[prefix + "consecutive_exceedance_bins"]).sum()),
            "abstention_mismatches": int((data[prefix + "unsupported_pattern_flag"] != (raw.notna() & ~calibrated)).sum()),
            "insufficient_subsystem_violations": int(
                (
                    raw.notna()
                    & available.lt(
                        specification["minimum_subsystems"]
                    )
                ).sum()
            ),

            "calibrated_without_raw_score": int(
                (
                    calibrated
                    & raw.isna()
                ).sum()
            ),

            "invalid_tail_fractions": int(
                (
                    calibrated
                    & (
                        tail.le(0)
                        | tail.gt(1)
                    )
                ).sum()
            ),

            "invalid_condition_indicators": int(
                (
                    indicator.notna()
                    & (
                        indicator.lt(0)
                        | indicator.gt(100)
                    )
                ).sum()
            ),

            "condition_formula_mismatches": int(
                (
                    ~np.isclose(
                        indicator[calibrated],
                        100 * tail[calibrated],
                    )
                ).sum()
            ),

            "anomaly_formula_mismatches": int(
                (
                    ~np.isclose(
                        anomaly[calibrated],
                        -np.log10(tail[calibrated]),
                    )
                ).sum()
            ),

            "contribution_sum_mismatches": int(
                (
                    ~np.isclose(
                        contribution_sum[
                            contribution_valid
                        ],
                        1.0,
                    )
                ).sum()
            ),

            "smoothing_without_current_score": int(
                (
                    data[
                        prefix + "smoothed_anomaly_score"
                    ].notna()
                    & anomaly.isna()
                ).sum()
            ),

            "persistent_without_exceedance": int(
                (
                    data[
                        prefix + "persistent_anomaly_flag"
                    ]
                    & ~data[
                        prefix + "tail_exceedance_flag"
                    ]
                ).sum()
            ),

            "availability_flag_mismatches": int(
                (
                    data[
                        prefix + "calibrated_available_flag"
                    ]
                    != calibrated
                ).sum()
            ),

            "infinite_values": int(
                np.isinf(numeric).sum()
            ),
        }

        records.append({
            "configuration": name,
            **checks,
            "passed": all(
                value == 0
                for value in checks.values()
            ),
        })

    report = pd.DataFrame(records)

    if not report["passed"].all():
        raise RuntimeError(
            "Health index integrity validation failed:\n"
            + report.to_string(index=False)
        )

    return report


# ============================================================
# 10. SERIALIZATION
# ============================================================

def save_health_index_model(
    path: str | Path,
    channel_references: dict,
    fusion_references: dict,
    config: dict,
) -> None:

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "schema_version": 1,
        "indicator_type": (
            "relative_operational_condition"
        ),
        "verified_healthy_reference": False,
        "verified_failure_reference": False,
        "failure_probability": False,
        "configuration": config,
        "channel_order": list(config["channels"]),
        "subsystem_order": list(SUBSYSTEMS),
        "channel_references": channel_references,
        "fusion_references": fusion_references,
    }

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def load_health_index_model(
    path: str | Path,
) -> dict:

    payload = json.loads(
        Path(path).read_text(encoding="utf-8")
    )

    if payload.get("schema_version") != 1:
        raise ValueError(
            "Unsupported health index model schema."
        )

    return payload