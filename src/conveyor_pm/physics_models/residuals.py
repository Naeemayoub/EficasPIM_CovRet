
"""
Unified calibration-based residual normalization.

PIM_CovRet
Part 5.9

All calibration parameters are estimated exclusively
from the designated calibration partition.

The generated scores represent operational deviations,
not failure probabilities or remaining useful life.
"""

from __future__ import annotations

import json

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ============================================================
# 1. Numerical utilities
# ============================================================

VALID_DIRECTIONS = {
    "two_sided",
    "upper",
    "lower",
}


def finite_numeric(
    values: pd.Series,
) -> pd.Series:

    result = pd.to_numeric(
        values,
        errors="coerce",
    ).astype(float)

    return result.where(
        np.isfinite(result)
    )


def require_columns(
    data: pd.DataFrame,
    columns: list[str],
) -> None:

    missing = [
        column
        for column in columns
        if column not in data.columns
    ]

    if missing:
        raise KeyError(
            f"Missing required columns: {missing}"
        )


def speed_band(
    speed: pd.Series,
    width_rpm: float,
) -> pd.Series:

    if not np.isfinite(width_rpm) or width_rpm <= 0:
        raise ValueError(
            "Speed-band width must be positive."
        )

    values = finite_numeric(speed).abs()

    return np.floor(
        values / width_rpm
    ).astype("Int64")


def directional_magnitude(
    values: np.ndarray,
    centre: float,
    direction: str,
) -> np.ndarray:

    values = np.asarray(
        values,
        dtype=float,
    )

    difference = values - centre

    if direction == "two_sided":
        return np.abs(difference)

    if direction == "upper":
        return np.maximum(
            difference,
            0.0,
        )

    if direction == "lower":
        return np.maximum(
            -difference,
            0.0,
        )

    raise ValueError(
        f"Unsupported direction: {direction}"
    )


def robust_scale(
    values: np.ndarray,
    mad_factor: float = 1.4826,
    iqr_factor: float = 1.349,
) -> tuple[float, float, str]:

    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[
        np.isfinite(values)
    ]

    if values.size == 0:
        return np.nan, np.nan, "unavailable"

    centre = float(
        np.median(values)
    )

    mad = float(
        np.median(
            np.abs(values - centre)
        )
    )

    mad_scale = mad_factor * mad

    if np.isfinite(mad_scale) and mad_scale > 0:
        return centre, mad_scale, "MAD"

    q25, q75 = np.quantile(
        values,
        [0.25, 0.75],
    )

    iqr_scale = float(
        (q75 - q25) / iqr_factor
    )

    if np.isfinite(iqr_scale) and iqr_scale > 0:
        return centre, iqr_scale, "IQR"

    return centre, np.nan, "zero_scale"


def empirical_tail_fraction(
    sorted_reference: np.ndarray,
    observed_magnitude: np.ndarray,
) -> np.ndarray:

    reference = np.asarray(
        sorted_reference,
        dtype=float,
    )

    observed = np.asarray(
        observed_magnitude,
        dtype=float,
    )

    if reference.size == 0:
        raise ValueError(
            "Empty empirical reference."
        )

    if not np.isfinite(reference).all():
        raise ValueError(
            "Nonfinite empirical reference."
        )

    if np.any(np.diff(reference) < 0):
        raise ValueError(
            "Empirical reference must be sorted."
        )

    result = np.full(
        observed.shape,
        np.nan,
        dtype=float,
    )

    valid = np.isfinite(observed)

    # side='left' retains ties in the exceedance count.
    insertion_index = np.searchsorted(
        reference,
        observed[valid],
        side="left",
    )

    exceedance_count = (
        reference.size - insertion_index
    )

    result[valid] = (
        1.0 + exceedance_count
    ) / (
        reference.size + 1.0
    )

    return result


# ============================================================
# 2. Calibration reference structure
# ============================================================

@dataclass
class ResidualCalibration:

    channel: str
    band: int | None

    observations: int
    acquisition_dates: int

    centre: float
    scale: float
    scale_method: str

    direction: str

    residual_minimum: float
    residual_maximum: float

    speed_minimum: float
    speed_maximum: float

    supported: bool

    empirical_reference: np.ndarray

    def to_dict(
        self,
        include_reference: bool = True,
    ) -> dict[str, Any]:

        result = {
            "channel": self.channel,
            "band": self.band,
            "observations": self.observations,
            "acquisition_dates": self.acquisition_dates,
            "centre": self.centre,
            "scale": self.scale,
            "scale_method": self.scale_method,
            "direction": self.direction,
            "residual_minimum": self.residual_minimum,
            "residual_maximum": self.residual_maximum,
            "speed_minimum": self.speed_minimum,
            "speed_maximum": self.speed_maximum,
            "supported": self.supported,
        }

        for key, value in result.items():

            if isinstance(value, float):
                if not np.isfinite(value):
                    result[key] = None

        if include_reference:

            # Lossless compression of tied empirical values.
            unique_values, counts = np.unique(
                self.empirical_reference,
                return_counts=True,
            )

            result["empirical_values"] = (
                unique_values.tolist()
            )

            result["empirical_counts"] = (
                counts.tolist()
            )

        return result

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any],
    ) -> "ResidualCalibration":

        values = np.asarray(
            payload["empirical_values"],
            dtype=float,
        )

        counts = np.asarray(
            payload["empirical_counts"],
            dtype=int,
        )

        if len(values) != len(counts):
            raise ValueError(
                "Invalid empirical reference payload."
            )

        if np.any(counts <= 0):
            raise ValueError(
                "Invalid empirical reference counts."
            )

        reference = np.repeat(
            values,
            counts,
        )

        fields = {
            key: value
            for key, value in payload.items()
            if key not in {
                "empirical_values",
                "empirical_counts",
            }
        }

        numeric_fields = [
            "centre",
            "scale",
            "residual_minimum",
            "residual_maximum",
            "speed_minimum",
            "speed_maximum",
        ]

        for field in numeric_fields:

            if fields[field] is None:
                fields[field] = np.nan

        result = cls(
            **fields,
            empirical_reference=reference,
        )

        if len(reference) != result.observations:
            raise ValueError(
                "Calibration observation count mismatch."
            )

        return result


# ============================================================
# 3. Canonical residual dataset
# ============================================================

def residual_column(
    channel: str,
) -> str:

    return f"residual_input_{channel}"


def context_column(
    channel: str,
) -> str:

    return f"residual_context_speed_{channel}"


def validate_residual_dataset(
    data: pd.DataFrame,
    config: dict,
) -> None:

    columns = config["columns"]

    timestamp = columns["timestamp"]
    availability = columns["availability_timestamp"]
    segment = columns["segment"]
    date = columns["date"]
    partition = columns["partition"]

    require_columns(
        data,
        [
            timestamp,
            availability,
            segment,
            date,
            partition,
        ],
    )

    keys = [segment, timestamp]

    if data[keys].isna().any().any():
        raise ValueError(
            "Missing temporal identifiers."
        )

    if data.duplicated(keys).any():
        raise ValueError(
            "Duplicate residual dataset keys."
        )

    time = pd.to_datetime(
        data[timestamp],
        utc=True,
        errors="raise",
    )

    available = pd.to_datetime(
        data[availability],
        utc=True,
        errors="raise",
    )

    if time.isna().any() or available.isna().any():
        raise ValueError(
            "Missing temporal timestamps."
        )

    if not (
        available == time + pd.Timedelta(seconds=1)
    ).all():
        raise ValueError(
            "Invalid data availability timestamps."
        )

    if data[[date, partition]].isna().any().any():
        raise ValueError(
            "Missing partition metadata."
        )

    valid_partitions = {
        "train",
        "calibration",
        "evaluation",
    }

    actual_partitions = set(
        data[partition].unique()
    )

    if not actual_partitions.issubset(
        valid_partitions
    ):
        raise ValueError(
            "Unexpected reference partition."
        )

    date_partition_counts = (
        data.groupby(date)[partition]
        .nunique()
    )

    if date_partition_counts.gt(1).any():
        raise ValueError(
            "Acquisition date crosses partitions."
        )

    segment_partition_counts = (
        data.groupby(segment)[partition]
        .nunique()
    )

    if segment_partition_counts.gt(1).any():
        raise ValueError(
            "Acquisition segment crosses partitions."
        )

    for channel in config["channels"]:

        require_columns(
            data,
            [
                residual_column(channel),
                context_column(channel),
            ],
        )


# ============================================================
# 4. Unified residual normalizer
# ============================================================

class UnifiedResidualNormalizer:

    SCHEMA_VERSION = 1

    def __init__(
        self,
        config: dict,
    ):

        self.config = config

        self.channels = config["channels"]

        settings = config["calibration"]

        self.width = float(
            settings["speed_band_width_rpm"]
        )

        self.minimum_observations = int(
            settings["minimum_observations"]
        )

        self.minimum_dates = int(
            settings["minimum_dates"]
        )

        self.mad_factor = float(
            settings.get(
                "mad_consistency_factor",
                1.4826,
            )
        )

        self.iqr_factor = float(
            settings.get(
                "iqr_consistency_factor",
                1.349,
            )
        )

        self.tail_levels = [
            float(level)
            for level in settings[
                "empirical_tail_levels"
            ]
        ]

        if settings["partition"] != "calibration":
            raise ValueError(
                "Only calibration fitting is permitted."
            )

        if settings.get("allow_global_fallback", False):
            raise ValueError(
                "Global fallback is not permitted."
            )

        if settings.get("allow_unsupported_context", False):
            raise ValueError(
                "Unsupported context scoring is forbidden."
            )

        if self.width <= 0:
            raise ValueError(
                "Invalid speed-band width."
            )

        if self.minimum_observations < 1:
            raise ValueError(
                "Invalid observation requirement."
            )

        if self.minimum_dates < 1:
            raise ValueError(
                "Invalid date requirement."
            )

        if (
            not np.isfinite(self.mad_factor)
            or not np.isfinite(self.iqr_factor)
            or self.mad_factor <= 0
            or self.iqr_factor <= 0
        ):
            raise ValueError(
                "Invalid scale factors."
            )

        for level in self.tail_levels:

            if not 0 < level < 1:
                raise ValueError(
                    "Invalid empirical tail level."
                )

        for channel, specification in self.channels.items():

            if specification["direction"] not in VALID_DIRECTIONS:
                raise ValueError(
                    f"Invalid direction for {channel}."
                )

        self.references: dict[
            str,
            dict[int, ResidualCalibration],
        ] = {}

        self.global_references: dict[
            str,
            ResidualCalibration,
        ] = {}

        self.fitted = False

    # --------------------------------------------------------
    # Fit individual calibration population
    # --------------------------------------------------------

    def _fit_reference(
        self,
        channel: str,
        band: int | None,
        population: pd.DataFrame,
    ) -> ResidualCalibration:

        values = population[
            "residual"
        ].to_numpy(dtype=float)

        speeds = population[
            "speed"
        ].to_numpy(dtype=float)

        observations = len(values)

        dates = int(
            population["date"].nunique()
        )

        direction = self.channels[
            channel
        ]["direction"]

        centre, scale, method = robust_scale(
            values,
            self.mad_factor,
            self.iqr_factor,
        )

        supported = bool(
            observations >= self.minimum_observations
            and dates >= self.minimum_dates
        )

        if observations:

            magnitudes = directional_magnitude(
                values,
                centre,
                direction,
            )

            reference = np.sort(
                magnitudes
            )

            residual_minimum = float(
                np.min(values)
            )

            residual_maximum = float(
                np.max(values)
            )

            speed_minimum = float(
                np.min(speeds)
            )

            speed_maximum = float(
                np.max(speeds)
            )

        else:

            reference = np.array(
                [],
                dtype=float,
            )

            residual_minimum = np.nan
            residual_maximum = np.nan
            speed_minimum = np.nan
            speed_maximum = np.nan

        return ResidualCalibration(
            channel=channel,
            band=band,
            observations=observations,
            acquisition_dates=dates,
            centre=centre,
            scale=scale,
            scale_method=method,
            direction=direction,
            residual_minimum=residual_minimum,
            residual_maximum=residual_maximum,
            speed_minimum=speed_minimum,
            speed_maximum=speed_maximum,
            supported=supported,
            empirical_reference=reference,
        )

    # --------------------------------------------------------
    # Calibration-only fitting
    # --------------------------------------------------------

    def fit(
        self,
        data: pd.DataFrame,
    ) -> "UnifiedResidualNormalizer":

        validate_residual_dataset(
            data,
            self.config,
        )

        partition = self.config[
            "columns"
        ]["partition"]

        date = self.config[
            "columns"
        ]["date"]

        if not data[partition].eq(
            "calibration"
        ).all():

            raise ValueError(
                "fit() requires calibration-only data."
            )

        if data.empty:
            raise ValueError(
                "Empty calibration partition."
            )

        self.references = {}
        self.global_references = {}

        for channel in self.channels:

            population = pd.DataFrame({
                "residual": finite_numeric(
                    data[residual_column(channel)]
                ),
                "speed": finite_numeric(
                    data[context_column(channel)]
                ).abs(),
                "date": data[date],
            })

            population = population.dropna(
                subset=[
                    "residual",
                    "speed",
                    "date",
                ]
            ).copy()

            population["band"] = speed_band(
                population["speed"],
                self.width,
            )

            self.global_references[channel] = (
                self._fit_reference(
                    channel,
                    None,
                    population,
                )
            )

            self.references[channel] = {}

            for band, group in population.groupby(
                "band",
                sort=True,
            ):

                reference = self._fit_reference(
                    channel,
                    int(band),
                    group,
                )

                self.references[channel][
                    int(band)
                ] = reference

        self.fitted = True

        return self

    # --------------------------------------------------------
    # Apply frozen calibration references
    # --------------------------------------------------------

    def transform(
        self,
        data: pd.DataFrame,
    ) -> pd.DataFrame:

        if not self.fitted:
            raise RuntimeError(
                "Normalizer has not been fitted."
            )

        validate_residual_dataset(
            data,
            self.config,
        )

        original_index = data.index

        data = data.reset_index(
            drop=True
        )

        n = len(data)

        metadata = self.config["columns"]

        result = data[
            [
                metadata["timestamp"],
                metadata["availability_timestamp"],
                metadata["segment"],
                metadata["date"],
                metadata["partition"],
            ]
        ].copy()

        generated = {}

        for channel, specification in self.channels.items():

            prefix = f"phys_norm_{channel}_"

            residual = finite_numeric(
                data[residual_column(channel)]
            )

            speed = finite_numeric(
                data[context_column(channel)]
            ).abs()

            bands = speed_band(
                speed,
                self.width,
            )

            residual_array = residual.to_numpy(
                dtype=float
            )

            speed_array = speed.to_numpy(
                dtype=float
            )

            residual_available = np.isfinite(
                residual_array
            )

            context_available = np.isfinite(
                speed_array
            )

            centre = np.full(n, np.nan)
            scale = np.full(n, np.nan)

            z = np.full(n, np.nan)
            directional_z = np.full(n, np.nan)

            tail = np.full(n, np.nan)
            anomaly = np.full(n, np.nan)

            calibration_count = np.zeros(
                n,
                dtype=np.int64,
            )

            calibration_dates = np.zeros(
                n,
                dtype=np.int64,
            )

            band_supported = np.zeros(
                n,
                dtype=bool,
            )

            context_supported = np.zeros(
                n,
                dtype=bool,
            )

            zero_scale = np.zeros(
                n,
                dtype=bool,
            )

            outside_residual_range = np.zeros(
                n,
                dtype=bool,
            )

            empirical_resolution = np.full(
                n,
                np.nan,
            )

            method = np.full(
                n,
                "unavailable",
                dtype=object,
            )

            for band, reference in self.references[
                channel
            ].items():

                band_mask = bands.eq(
                    band
                ).fillna(False).to_numpy(
                    dtype=bool
                )

                calibration_count[
                    band_mask
                ] = reference.observations

                calibration_dates[
                    band_mask
                ] = reference.acquisition_dates

                if not reference.supported:
                    continue

                band_supported[
                    band_mask
                ] = True

                # Conservative within-band marginal support.
                supported = (
                    band_mask
                    & context_available
                    & (
                        speed_array
                        >= reference.speed_minimum
                    )
                    & (
                        speed_array
                        <= reference.speed_maximum
                    )
                )

                context_supported[
                    supported
                ] = True

                centre[supported] = reference.centre
                scale[supported] = reference.scale

                method[supported] = (
                    reference.scale_method
                )

                eligible = (
                    supported
                    & residual_available
                )

                indices = np.flatnonzero(
                    eligible
                )

                if indices.size == 0:
                    continue

                observed = residual_array[
                    indices
                ]

                magnitude = directional_magnitude(
                    observed,
                    reference.centre,
                    reference.direction,
                )

                empirical = empirical_tail_fraction(
                    reference.empirical_reference,
                    magnitude,
                )

                tail[indices] = empirical

                anomaly[indices] = (
                    -np.log10(empirical)
                )

                empirical_resolution[indices] = (
                    1.0
                    / (reference.observations + 1.0)
                )

                outside_residual_range[indices] = (
                    (
                        observed
                        < reference.residual_minimum
                    )
                    | (
                        observed
                        > reference.residual_maximum
                    )
                )

                if (
                    np.isfinite(reference.scale)
                    and reference.scale > 0
                ):

                    standardized = (
                        observed - reference.centre
                    ) / reference.scale

                    standardized[
                        ~np.isfinite(standardized)
                    ] = np.nan

                    z[indices] = standardized

                    directional_z[indices] = (
                        directional_magnitude(
                            standardized,
                            0.0,
                            reference.direction,
                        )
                    )

                else:

                    zero_scale[indices] = True

            empirical_available = np.isfinite(
                anomaly
            )

            standardized_available = np.isfinite(
                z
            )

            generated[prefix + "residual"] = (
                residual_array
            )

            generated[prefix + "context_speed_rpm"] = (
                speed_array
            )

            generated[prefix + "speed_band"] = bands

            generated[prefix + "centre"] = centre

            generated[prefix + "scale"] = scale

            generated[prefix + "scale_method"] = method

            generated[prefix + "standardized_residual"] = z

            generated[prefix + "directional_z"] = (
                directional_z
            )

            generated[prefix + "empirical_tail_fraction"] = (
                tail
            )

            generated[prefix + "empirical_anomaly_score"] = (
                anomaly
            )

            generated[prefix + "empirical_resolution"] = (
                empirical_resolution
            )

            generated[prefix + "calibration_count"] = (
                calibration_count
            )

            generated[prefix + "calibration_dates"] = (
                calibration_dates
            )

            generated[prefix + "residual_available_flag"] = (
                residual_available
            )

            generated[prefix + "context_available_flag"] = (
                context_available
            )

            generated[prefix + "band_supported_flag"] = (
                band_supported
            )

            generated[prefix + "context_supported_flag"] = (
                context_supported
            )

            generated[prefix + "zero_scale_flag"] = (
                zero_scale
            )

            generated[prefix + "outside_residual_range_flag"] = (
                outside_residual_range
            )

            generated[prefix + "standardized_available_flag"] = (
                standardized_available
            )

            generated[prefix + "empirical_available_flag"] = (
                empirical_available
            )

            generated[prefix + "fusion_candidate_flag"] = (
                empirical_available
                & bool(
                    specification[
                        "candidate_for_fusion"
                    ]
                )
            )

            for level in self.tail_levels:

                label = str(
                    level
                ).replace(".", "p")

                flags = pd.array(
                    [pd.NA] * n,
                    dtype="boolean",
                )

                flags[empirical_available] = (
                    tail[empirical_available]
                    <= level
                )

                generated[
                    prefix
                    + f"tail_le_{label}_flag"
                ] = flags

        result = pd.concat(
            [
                result,
                pd.DataFrame(generated),
            ],
            axis=1,
        )

        result[
            "phys_norm_health_fusion_approved_flag"
        ] = False

        result.index = original_index

        return result

    # --------------------------------------------------------
    # Calibration reference report
    # --------------------------------------------------------

    def calibration_table(
        self,
    ) -> pd.DataFrame:

        if not self.fitted:
            raise RuntimeError(
                "Normalizer has not been fitted."
            )

        records = []

        for channel in self.channels:

            global_reference = self.global_references[
                channel
            ]

            record = global_reference.to_dict(
                include_reference=False
            )

            record["scope"] = "global_diagnostic"

            records.append(record)

            for reference in self.references[
                channel
            ].values():

                record = reference.to_dict(
                    include_reference=False
                )

                record["scope"] = "speed_band"

                records.append(record)

        table = pd.DataFrame(records)

        table["empirical_resolution"] = (
            1.0 / (table["observations"] + 1.0)
        ).where(
            table["observations"] > 0
        )

        return table

    # --------------------------------------------------------
    # Serialization
    # --------------------------------------------------------

    def save(
        self,
        path: str | Path,
    ) -> None:

        if not self.fitted:
            raise RuntimeError(
                "Cannot save an unfitted normalizer."
            )

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "configuration": self.config,
            "fit_partition": "calibration",
            "references": {
                channel: {
                    str(band): reference.to_dict()
                    for band, reference in references.items()
                }
                for channel, references
                in self.references.items()
            },
            "global_references": {
                channel: reference.to_dict()
                for channel, reference
                in self.global_references.items()
            },
            "health_fusion_approved": False,
        }

        temporary = path.with_suffix(
            path.suffix + ".tmp"
        )

        with temporary.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                payload,
                file,
                indent=2,
                allow_nan=False,
            )

        temporary.replace(path)

    @classmethod
    def load(
        cls,
        path: str | Path,
    ) -> "UnifiedResidualNormalizer":

        with Path(path).open(
            "r",
            encoding="utf-8",
        ) as file:

            payload = json.load(file)

        if payload["schema_version"] != cls.SCHEMA_VERSION:
            raise ValueError(
                "Unsupported normalizer schema."
            )

        if payload["fit_partition"] != "calibration":
            raise ValueError(
                "Invalid normalization fitting partition."
            )

        model = cls(
            payload["configuration"]
        )

        model.references = {
            channel: {
                int(band): ResidualCalibration.from_dict(
                    reference
                )
                for band, reference
                in references.items()
            }
            for channel, references
            in payload["references"].items()
        }

        model.global_references = {
            channel: ResidualCalibration.from_dict(
                reference
            )
            for channel, reference
            in payload["global_references"].items()
        }

        model.fitted = True

        return model


# ============================================================
# 5. Normalization evaluation
# ============================================================

def summarize_normalized_residuals(
    predictions: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:

    partition_column = config[
        "columns"
    ]["partition"]

    records = []

    for partition, group in predictions.groupby(
        partition_column,
        sort=False,
    ):

        for channel, specification in config[
            "channels"
        ].items():

            prefix = f"phys_norm_{channel}_"

            residual_available = group[
                prefix + "residual_available_flag"
            ].astype(bool)

            empirical_available = group[
                prefix + "empirical_available_flag"
            ].astype(bool)

            standardized_available = group[
                prefix + "standardized_available_flag"
            ].astype(bool)

            empirical = group.loc[
                empirical_available,
                prefix + "empirical_anomaly_score",
            ]

            tail = group.loc[
                empirical_available,
                prefix + "empirical_tail_fraction",
            ]

            standardized = group.loc[
                standardized_available,
                prefix + "directional_z",
            ]

            eligible_count = int(
                residual_available.sum()
            )

            scored_count = int(
                empirical_available.sum()
            )

            record = {
                "partition": partition,
                "channel": channel,
                "subsystem": specification["subsystem"],
                "direction": specification["direction"],
                "total_rows": len(group),
                "residual_available_rows": eligible_count,
                "empirical_scored_rows": scored_count,
                "standardized_scored_rows": int(
                    standardized_available.sum()
                ),
                "empirical_coverage_all_rows": (
                    scored_count / len(group)
                    if len(group)
                    else np.nan
                ),
                "empirical_coverage_available_residuals": (
                    scored_count / eligible_count
                    if eligible_count
                    else np.nan
                ),
                "zero_scale_rows": int(
                    group[
                        prefix + "zero_scale_flag"
                    ].sum()
                ),
                "unsupported_context_rows": int(
                    (
                        residual_available
                        & ~group[
                            prefix + "context_supported_flag"
                        ]
                    ).sum()
                ),
                "outside_residual_range_rows": int(
                    group[
                        prefix + "outside_residual_range_flag"
                    ].sum()
                ),
                "empirical_score_median": empirical.median(),
                "empirical_score_q95": empirical.quantile(0.95),
                "empirical_score_q99": empirical.quantile(0.99),
                "empirical_score_maximum": empirical.max(),
                "directional_z_median": standardized.median(),
                "directional_z_q95": standardized.quantile(0.95),
                "directional_z_q99": standardized.quantile(0.99),
                "candidate_for_fusion": bool(
                    specification["candidate_for_fusion"]
                ),
                "approved_for_health_fusion": False,
            }

            for level in config[
                "calibration"
            ]["empirical_tail_levels"]:

                label = str(
                    level
                ).replace(".", "p")

                record[
                    f"tail_le_{label}_count"
                ] = int(
                    tail.le(level).sum()
                )

                record[
                    f"tail_le_{label}_fraction"
                ] = (
                    float(tail.le(level).mean())
                    if len(tail)
                    else np.nan
                )

            records.append(record)

    return pd.DataFrame(records)


# ============================================================
# 6. Integrity verification
# ============================================================

def validate_normalized_predictions(
    original: pd.DataFrame,
    predictions: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:

    columns = config["columns"]

    keys = [
        columns["segment"],
        columns["timestamp"],
        columns["availability_timestamp"],
        columns["date"],
        columns["partition"],
    ]

    if len(original) != len(predictions):
        raise AssertionError(
            "Normalization changed the row count."
        )

    pd.testing.assert_frame_equal(
        original[keys].reset_index(drop=True),
        predictions[keys].reset_index(drop=True),
        check_dtype=True,
    )

    records = []

    for channel in config["channels"]:

        prefix = f"phys_norm_{channel}_"

        residual = predictions[
            prefix + "residual"
        ]

        empirical = predictions[
            prefix + "empirical_anomaly_score"
        ]

        tail = predictions[
            prefix + "empirical_tail_fraction"
        ]

        z = predictions[
            prefix + "standardized_residual"
        ]

        centre = predictions[
            prefix + "centre"
        ]

        scale = predictions[
            prefix + "scale"
        ]

        supported = predictions[
            prefix + "context_supported_flag"
        ]

        empirical_available = predictions[
            prefix + "empirical_available_flag"
        ]

        standardized_available = predictions[
            prefix + "standardized_available_flag"
        ]

        score_mask = empirical.notna()

        z_mask = z.notna()

        expected_residual = finite_numeric(
            original[residual_column(channel)]
        ).to_numpy(dtype=float)

        residual_consistent = np.isclose(
            residual.to_numpy(dtype=float),
            expected_residual,
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        )

        expected_z = (
            residual[z_mask] - centre[z_mask]
        ) / scale[z_mask]

        z_consistent = np.isclose(
            z[z_mask],
            expected_z,
            rtol=1e-10,
            atol=1e-12,
        )

        empirical_consistent = np.isclose(
            empirical[score_mask],
            -np.log10(tail[score_mask]),
            rtol=1e-10,
            atol=1e-12,
        )

        resolution = predictions[
            prefix + "empirical_resolution"
        ]

        numeric = predictions[
            [
                prefix + "residual",
                prefix + "centre",
                prefix + "scale",
                prefix + "standardized_residual",
                prefix + "directional_z",
                prefix + "empirical_tail_fraction",
                prefix + "empirical_anomaly_score",
            ]
        ].to_numpy(dtype=float)

        record = {
            "channel": channel,
            "residual_value_mismatches": int(
                (~residual_consistent).sum()
            ),
            "unsupported_empirical_scores": int(
                (score_mask & ~supported).sum()
            ),
            "unsupported_standardized_scores": int(
                (z_mask & ~supported).sum()
            ),
            "scores_without_residuals": int(
                (
                    (score_mask | z_mask)
                    & residual.isna()
                ).sum()
            ),
            "invalid_standardized_scales": int(
                (
                    z_mask
                    & (
                        scale.isna()
                        | scale.le(0)
                    )
                ).sum()
            ),
            "invalid_tail_fractions": int(
                (
                    score_mask
                    & (
                        tail.isna()
                        | tail.le(0)
                        | tail.gt(1)
                        | tail.lt(resolution)
                    )
                ).sum()
            ),
            "empirical_availability_mismatches": int(
                (
                    empirical_available
                    != score_mask
                ).sum()
            ),
            "standardized_availability_mismatches": int(
                (
                    standardized_available
                    != z_mask
                ).sum()
            ),
            "standardized_formula_mismatches": int(
                (~z_consistent).sum()
            ),
            "empirical_formula_mismatches": int(
                (~empirical_consistent).sum()
            ),
            "infinite_values": int(
                np.isinf(numeric).sum()
            ),
        }

        record["passed"] = all(
            value == 0
            for key, value in record.items()
            if key != "channel"
        )

        records.append(record)

    report = pd.DataFrame(records)

    if not report["passed"].all():

        raise AssertionError(
            "Residual normalization integrity failed:\n"
            + report.to_string(index=False)
        )

    if predictions[
        "phys_norm_health_fusion_approved_flag"
    ].any():

        raise AssertionError(
            "Premature health-fusion approval."
        )

    return report