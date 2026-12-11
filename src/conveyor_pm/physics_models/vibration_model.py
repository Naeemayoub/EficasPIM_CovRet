
"""
Physics-informed operational vibration reference models.

PIM_CovRet.

The available vibration measurements are recorded fatigue and
impact indicators, not raw vibration waveforms.

The models estimate operational conditional quantiles and do
not represent identified mechanical transfer functions.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import time
import numpy as np
import pandas as pd

from sklearn.linear_model import QuantileRegressor


PARTITIONS = ("train", "calibration", "evaluation")

TARGETS = ("fatigue", "impact")


MODEL_TERMS = {
    "V0": (),
    "V1": ("speed_scaled",),
    "V2": (
        "speed_scaled",
        "speed_squared",
    ),
    "V3": (
        "speed_scaled",
        "speed_squared",
        "current",
    ),
    "V3M": (
        "speed_scaled",
        "speed_squared",
        "current",
    ),
    "V4": (
        "speed_scaled",
        "speed_squared",
        "current",
        "tension",
    ),
    "V4M": (
        "speed_scaled",
        "speed_squared",
        "current",
        "tension",
    ),
    "V5": (
        "speed_scaled",
        "speed_squared",
        "current",
        "tension",
        "vision",
    ),
}


# ============================================================
# 1. NUMERICAL UTILITIES
# ============================================================


def finite_numeric(series):

    values = pd.to_numeric(
        series,
        errors="coerce",
    ).astype(float)

    return values.where(np.isfinite(values))


def require_columns(df, columns):

    missing = [
        column
        for column in columns
        if column not in df.columns
    ]

    if missing:
        raise KeyError(
            f"Missing required columns: {missing}"
        )


def require_partition(df, partition):

    require_columns(df, ["partition"])

    if df.empty:
        raise ValueError("Empty partition.")

    if df["partition"].isna().any():
        raise ValueError("Missing partition labels.")

    if set(df["partition"].unique()) != {partition}:

        raise ValueError(
            f"Expected only '{partition}' observations."
        )


def transform_vibration(values, scale):

    scale = float(scale)

    if not np.isfinite(scale) or scale <= 0:

        raise ValueError(
            "Transformation scale must be positive."
        )

    values = np.asarray(values, dtype=float)

    output = np.full(
        values.shape,
        np.nan,
        dtype=float,
    )

    valid = (
        np.isfinite(values)
        & (values >= 0)
    )

    output[valid] = np.log1p(
        values[valid] / scale
    )

    return output


def inverse_vibration(values, scale):

    scale = float(scale)

    if not np.isfinite(scale) or scale <= 0:

        raise ValueError(
            "Transformation scale must be positive."
        )

    values = np.asarray(values, dtype=float)

    output = np.full(
        values.shape,
        np.nan,
        dtype=float,
    )

    valid = np.isfinite(values)

    with np.errstate(over="ignore", invalid="ignore"):

        output[valid] = (
            scale * np.expm1(values[valid])
        )

    output[~np.isfinite(output)] = np.nan

    return output


def robust_location_scale(
    values,
    minimum_observations=100,
    allow_iqr_fallback=True,
):

    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[np.isfinite(values)]

    result = {
        "observations": int(len(values)),
        "location": None,
        "scale": None,
        "method": "insufficient_observations",
        "valid": False,
    }

    if len(values) < int(minimum_observations):
        return result

    location = float(np.median(values))

    mad = float(
        np.median(
            np.abs(values - location)
        )
    )

    scale = 1.4826 * mad

    result["location"] = location

    if scale > 0 and np.isfinite(scale):

        result.update({
            "scale": float(scale),
            "method": "mad",
            "valid": True,
        })

        return result

    if allow_iqr_fallback:

        q25, q75 = np.quantile(
            values,
            [0.25, 0.75],
        )

        scale = float(
            (q75 - q25) / 1.349
        )

        if scale > 0 and np.isfinite(scale):

            result.update({
                "scale": scale,
                "method": "iqr",
                "valid": True,
            })

            return result

    result["method"] = "zero_scale"

    return result


def pinball_loss(observed, expected, quantile):

    observed = np.asarray(
        observed,
        dtype=float,
    )

    expected = np.asarray(
        expected,
        dtype=float,
    )

    residual = observed - expected

    return np.maximum(
        quantile * residual,
        (quantile - 1.0) * residual,
    )


# ============================================================
# 2. TEMPORAL AND PARTITION VALIDATION
# ============================================================


def validate_reference_data(data, sampling_interval):

    require_columns(
        data,
        [
            "timestamp",
            "availability_timestamp",
            "segment",
            "date",
            "partition",
        ],
    )

    if not data.index.is_unique:
        raise ValueError("Nonunique row index.")

    keys = [
        "timestamp",
        "segment",
        "date",
        "partition",
        "availability_timestamp",
    ]

    if data[keys].isna().any().any():
        raise ValueError("Missing reference metadata.")

    if data.duplicated(
        ["segment", "timestamp"]
    ).any():

        raise ValueError(
            "Duplicate segment-timestamp keys."
        )

    if set(data["partition"].unique()) != set(PARTITIONS):

        raise ValueError(
            "Unexpected reference partitions."
        )

    date_partition_counts = (
        data.groupby("date")["partition"]
        .nunique()
    )

    if date_partition_counts.gt(1).any():

        raise ValueError(
            "Acquisition date leakage detected."
        )

    segment_partition_counts = (
        data.groupby("segment")["partition"]
        .nunique()
    )

    if segment_partition_counts.gt(1).any():

        raise ValueError(
            "Segment leakage detected."
        )

    timestamp_date = (
        data["timestamp"]
        .dt.strftime("%Y-%m-%d")
    )

    if not timestamp_date.eq(
        data["date"]
    ).all():

        raise ValueError(
            "Timestamp/acquisition date mismatch."
        )

    for left, right in zip(
        PARTITIONS[:-1],
        PARTITIONS[1:],
    ):

        left_end = data.loc[
            data["partition"].eq(left),
            "timestamp",
        ].max()

        right_start = data.loc[
            data["partition"].eq(right),
            "timestamp",
        ].min()

        if left_end >= right_start:

            raise ValueError(
                "Chronological partition overlap."
            )

    expected_availability = (
        data["timestamp"]
        + pd.to_timedelta(
            sampling_interval,
            unit="s",
        )
    )

    if not data[
        "availability_timestamp"
    ].eq(expected_availability).all():

        raise ValueError(
            "Unexpected observation availability timestamps."
        )

    delta = (
        data.groupby(
            "segment",
            sort=False,
        )["timestamp"]
        .diff()
        .dt.total_seconds()
    )

    invalid_delta = (
        delta.notna()
        & ~np.isclose(
            delta,
            sampling_interval,
            rtol=0.0,
            atol=1e-6,
        )
    )

    if invalid_delta.any():

        raise ValueError(
            "Irregular within-segment time grid."
        )


# ============================================================
# 3. CAUSAL OPERATING CONTEXT
# ============================================================


def prepare_vibration_reference_data(
    raw,
    config,
):

    columns = config["columns"]

    require_columns(
        raw,
        list(columns.values()),
    )

    data = raw[
        list(columns.values())
    ].rename(
        columns={
            value: key
            for key, value in columns.items()
        }
    ).copy()

    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        utc=True,
        errors="raise",
    )

    data["availability_timestamp"] = pd.to_datetime(
        data["availability_timestamp"],
        utc=True,
        errors="raise",
    )

    data["date"] = pd.to_datetime(
        data["date"],
        errors="raise",
    ).dt.strftime("%Y-%m-%d")

    data["segment"] = (
        data["segment"].astype("string")
    )

    data["partition"] = (
        data["partition"].astype("string")
    )

    data = data.sort_values(
        ["segment", "timestamp"],
        kind="stable",
    ).reset_index(drop=True)

    eligibility = config["eligibility"]

    sampling_interval = float(
        eligibility["sampling_interval_seconds"]
    )

    if sampling_interval <= 0:
        raise ValueError("Invalid sampling interval.")

    validate_reference_data(
        data,
        sampling_interval,
    )

    numeric_columns = [
        "speed",
        "current",
        "tension",
        "fatigue",
        "impact",
        "vision",
    ]

    for column in numeric_columns:

        data[column] = finite_numeric(
            data[column]
        )

    for column in [
        "current",
        "fatigue",
        "impact",
        "vision",
    ]:

        data[column] = data[column].where(
            data[column].ge(0)
        )

    if eligibility.get(
        "require_positive_tension",
        True,
    ):

        data["tension"] = data["tension"].where(
            data["tension"].gt(0)
        )

    # Detection counts must be nonnegative integers.

    data["vision"] = data["vision"].where(
        data["vision"].eq(
            np.floor(data["vision"])
        )
    )

    data["speed_abs"] = (
        data["speed"].abs()
    )

    data["speed_scaled"] = (
        data["speed_abs"] / 1000.0
    )

    data["speed_squared"] = (
        data["speed_scaled"] ** 2
    )

    minimum_speed = float(
        eligibility["minimum_motor_speed_rpm"]
    )

    if eligibility.get(
        "forward_operation_only",
        True,
    ):

        running = data["speed"].gt(
            minimum_speed
        )

    else:

        running = data["speed_abs"].gt(
            minimum_speed
        )

    previous_speed = (
        data.groupby(
            "segment",
            sort=False,
        )["speed"]
        .shift(1)
    )

    previous_running = (
        running.groupby(
            data["segment"],
            sort=False,
        )
        .shift(1, fill_value=False)
    )

    delta_time = (
        data.groupby(
            "segment",
            sort=False,
        )["timestamp"]
        .diff()
        .dt.total_seconds()
    )

    consecutive = pd.Series(
        np.isclose(
            delta_time,
            sampling_interval,
            rtol=0.0,
            atol=1e-6,
        ),
        index=data.index,
    )

    same_direction = (
        np.sign(data["speed"])
        == np.sign(previous_speed)
    )

    valid_pair = (
        consecutive
        & running
        & previous_running
        & same_direction
        & data["speed"].notna()
        & previous_speed.notna()
    )

    gradient = (
        data["speed_abs"]
        - previous_speed.abs()
    ) / sampling_interval

    data["speed_gradient_rpm_s"] = (
        gradient.where(valid_pair)
    )

    # Conservative running-duration calculation.
    # Missing speed observations reset the duration.

    new_episode = (
        ~running
        | ~previous_running
        | ~consecutive
        | ~same_direction
    )

    episode = new_episode.cumsum()

    elapsed = (
        data.groupby(episode)
        .cumcount()
        .astype(float)
        * sampling_interval
    )

    data["running_elapsed_seconds"] = (
        elapsed.where(running)
    )

    startup_exclusion = float(
        eligibility.get(
            "startup_exclusion_seconds",
            5.0,
        )
    )

    steady = (
        valid_pair
        & data["speed_gradient_rpm_s"].abs().lt(
            float(
                eligibility[
                    "maximum_speed_gradient_rpm_s"
                ]
            )
        )
    )

    eligible = (
        running
        & data["running_elapsed_seconds"].ge(
            startup_exclusion
        )
    )

    if eligibility.get(
        "require_steady_operation",
        True,
    ):

        eligible &= steady

    data["running_flag"] = running

    data["steady_flag"] = steady

    data["operating_eligible"] = eligible

    for target in TARGETS:

        scale = float(
            config["transformation"][
                f"{target}_scale"
            ]
        )

        data[f"{target}_transformed"] = (
            transform_vibration(
                data[target],
                scale,
            )
        )

    return data


# ============================================================
# 4. MODEL INPUT ELIGIBILITY
# ============================================================


def model_input_columns(model_id):

    if model_id not in MODEL_TERMS:

        raise ValueError(
            f"Unknown model: {model_id}"
        )

    columns = ["speed_scaled"]

    terms = MODEL_TERMS[model_id]

    for column in [
        "current",
        "tension",
        "vision",
    ]:

        if column in terms:
            columns.append(column)

    return columns


def model_eligibility(
    data,
    model_id,
    target,
    require_target=True,
):

    if target not in TARGETS:
        raise ValueError("Unknown vibration target.")

    columns = model_input_columns(
        model_id
    )

    require_columns(
        data,
        [
            "operating_eligible",
            *columns,
        ],
    )

    mask = (
        data["operating_eligible"]
        .fillna(False)
        .astype(bool)
    )

    for column in columns:

        mask &= np.isfinite(
            data[column].to_numpy(dtype=float)
        )

    if require_target:

        mask &= np.isfinite(
            data[
                f"{target}_transformed"
            ].to_numpy(dtype=float)
        )

    return mask


def build_design_matrix(data, model_id):

    terms = MODEL_TERMS[model_id]

    if not terms:

        return np.empty(
            (len(data), 0),
            dtype=float,
        )

    require_columns(
        data,
        list(terms),
    )

    return data[
        list(terms)
    ].to_numpy(dtype=float)


# ============================================================
# 5. QUANTILE REGRESSION
# ============================================================


def fit_quantile_equation(
    X,
    y,
    quantile,
    config,
):

    X = np.asarray(X, dtype=float)

    y = np.asarray(y, dtype=float)

    quantile = float(quantile)

    if not 0 < quantile < 1:
        raise ValueError("Invalid quantile.")

    if X.ndim != 2 or y.ndim != 1:

        raise ValueError(
            "Invalid design matrix dimensions."
        )

    if len(X) != len(y):

        raise ValueError(
            "Design and target lengths differ."
        )

    if not np.isfinite(X).all():

        raise ValueError(
            "Nonfinite design matrix."
        )

    if not np.isfinite(y).all():

        raise ValueError(
            "Nonfinite target."
        )

    minimum = int(
        config["minimum_training_observations"]
    )

    if len(y) < minimum:

        raise ValueError(
            "Insufficient training observations."
        )

    # Constant conditional quantile.

    if X.shape[1] == 0:

        return {
            "intercept": float(
                np.quantile(y, quantile)
            ),
            "coefficients": [],
            "quantile": quantile,
            "rank": 1,
            "condition_number": 1.0,
            "iterations": 0,
            "observations": int(len(y)),
        }

    # Numerical scaling without changing the final equation.

    feature_scale = np.sqrt(
        np.mean(X ** 2, axis=0)
    )

    if np.any(feature_scale <= 0):

        raise ValueError(
            "Zero-scale explanatory variable."
        )

    X_scaled = X / feature_scale

    design = np.column_stack(
        [
            np.ones(len(y)),
            X_scaled,
        ]
    )

    rank = int(
        np.linalg.matrix_rank(design)
    )

    condition = float(
        np.linalg.cond(design)
    )

    if config.get(
        "require_full_rank",
        True,
    ):

        if rank != design.shape[1]:

            raise ValueError(
                "Rank-deficient vibration reference."
            )

    maximum_condition = float(
        config["maximum_condition_number"]
    )

    if (
        not np.isfinite(condition)
        or condition > maximum_condition
    ):

        raise ValueError(
            f"Excessive condition number: {condition}"
        )

    estimator = QuantileRegressor(
        quantile=quantile,
        alpha=float(config.get("alpha", 0.0)),
        fit_intercept=True,
        solver=config.get("solver", "highs"),
    )

    estimator.fit(
        X_scaled,
        y,
    )

    coefficients = (
        estimator.coef_
        / feature_scale
    )

    if (
        not np.isfinite(coefficients).all()
        or not np.isfinite(estimator.intercept_)
    ):

        raise RuntimeError(
            "Invalid fitted quantile parameters."
        )

    return {
        "intercept": float(
            estimator.intercept_
        ),
        "coefficients": coefficients.tolist(),
        "quantile": quantile,
        "rank": rank,
        "condition_number": condition,
        "iterations": int(
            getattr(estimator, "n_iter_", 0)
        ),
        "observations": int(len(y)),
    }


def predict_quantile_equation(X, equation):

    coefficients = np.asarray(
        equation["coefficients"],
        dtype=float,
    )

    return (
        float(equation["intercept"])
        + X @ coefficients
    )


# ============================================================
# 6. SERIALIZABLE REFERENCE MODEL
# ============================================================


@dataclass
class VibrationReferenceModel:

    model_id: str

    target: str

    transformation_scale: float

    terms: list

    median_equation: dict

    upper_equation: Optional[dict]

    input_ranges: dict

    training_rows: int

    training_dates: list

    calibration: Optional[dict] = None

    def to_dict(self):

        return asdict(self)

    @classmethod
    def from_dict(cls, payload):

        return cls(**payload)

    def predict(
        self,
        data,
        allow_extrapolation=False,
    ):

        index = data.index

        eligible = model_eligibility(
            data,
            self.model_id,
            self.target,
            require_target=False,
        )

        outside = pd.Series(
            False,
            index=index,
        )

        for column, limits in (
            self.input_ranges.items()
        ):

            outside |= (
                data[column].lt(limits[0])
                | data[column].gt(limits[1])
            )

        outside &= eligible

        prediction_mask = eligible.copy()

        if not allow_extrapolation:

            prediction_mask &= ~outside

        median = pd.Series(
            np.nan,
            index=index,
            dtype=float,
        )

        upper = median.copy()

        negative_median = pd.Series(
            False,
            index=index,
        )

        negative_upper = negative_median.copy()

        crossing = negative_median.copy()

        if prediction_mask.any():

            subset = data.loc[
                prediction_mask
            ]

            X = build_design_matrix(
                subset,
                self.model_id,
            )

            median.loc[subset.index] = (
                predict_quantile_equation(
                    X,
                    self.median_equation,
                )
            )

            negative_median = median.lt(0)

            # Do not silently clip invalid predictions.

            median = median.where(
                np.isfinite(median)
                & median.ge(0)
            )

            if self.upper_equation is not None:

                upper.loc[subset.index] = (
                    predict_quantile_equation(
                        X,
                        self.upper_equation,
                    )
                )

                negative_upper = upper.lt(0)

                upper = upper.where(
                    np.isfinite(upper)
                    & upper.ge(0)
                )

                crossing = (
                    median.notna()
                    & upper.notna()
                    & upper.lt(median)
                )

                # Abstain from upper-tail scoring when
                # independently fitted quantiles cross.

                upper = upper.mask(crossing)

        observed = data[self.target]

        observed_transformed = data[
            f"{self.target}_transformed"
        ]

        expected = pd.Series(
            inverse_vibration(
                median,
                self.transformation_scale,
            ),
            index=index,
        )

        upper_expected = pd.Series(
            inverse_vibration(
                upper,
                self.transformation_scale,
            ),
            index=index,
        )

        median = median.where(
            expected.notna()
        )

        upper = upper.where(
            upper_expected.notna()
        )

        residual = (
            observed_transformed - median
        )

        physical_residual = (
            observed - expected
        )

        upper_excess = (
            observed_transformed - upper
        ).clip(lower=0)

        upper_exceedance = (
            observed_transformed.gt(upper)
            .astype("boolean")
            .where(
                observed_transformed.notna()
                & upper.notna()
            )
        )

        standardized = pd.Series(
            np.nan,
            index=index,
            dtype=float,
        )

        if (
            self.calibration is not None
            and self.calibration["valid"]
        ):

            standardized = (
                residual
                - self.calibration["location"]
            ) / self.calibration["scale"]

            standardized = standardized.where(
                np.isfinite(standardized)
            )

        positive_score = (
            standardized.clip(lower=0)
        )

        return pd.DataFrame({
            "observed": observed,
            "observed_transformed":
                observed_transformed,
            "expected": expected,
            "expected_transformed": median,
            "upper_expected": upper_expected,
            "upper_transformed": upper,
            "residual": physical_residual,
            "transformed_residual": residual,
            "upper_excess": upper_excess,
            "upper_exceedance_flag":
                upper_exceedance,
            "standardized_residual": standardized,
            "positive_standardized_residual":
                positive_score,
            "input_eligible_flag": eligible,
            "target_available_flag":
                observed.notna(),
            "extrapolation_flag":
                outside.astype("boolean").where(
                    eligible
                ),
            "negative_median_flag":
                negative_median,
            "negative_upper_flag":
                negative_upper,
            "quantile_crossing_flag":
                crossing,
            "prediction_available_flag":
                expected.notna(),
            "residual_available_flag":
                residual.notna(),
            "upper_available_flag":
                upper_expected.notna(),
            "upper_score_available_flag":
                upper_excess.notna(),
            "standardized_available_flag":
                standardized.notna(),
        }, index=index)


def stratified_training_sample(
    data,
    config,
):

    """
    Deterministic proportional stratified sampling.

    Stratification:
        acquisition date
        motor speed band

    Sampling is independent of vibration target values.

    Identical eligible input populations produce
    identical sampled observations.
    """

    require_partition(
        data,
        "train",
    )

    sampling = config["fitting"].get(
        "subsampling",
        {},
    )

    if not sampling.get(
        "enabled",
        False,
    ):
        return data

    maximum = int(
        sampling.get(
            "maximum_training_observations",
            10000,
        )
    )

    seed = int(
        sampling.get(
            "random_seed",
            42,
        )
    )

    band_width = float(
        sampling.get(
            "speed_band_width_rpm",
            100.0,
        )
    )

    if maximum <= 0:
        raise ValueError(
            "Invalid maximum training observations."
        )

    if band_width <= 0:
        raise ValueError(
            "Invalid speed band width."
        )

    if len(data) <= maximum:
        return data

    working = data.copy()

    working["_sampling_speed_band"] = (
        np.floor(
            working["speed_abs"]
            / band_width
        ).astype(int)
    )

    groups = list(
        working.groupby(
            [
                "date",
                "_sampling_speed_band",
            ],
            sort=True,
            observed=True,
        )
    )

    counts = np.array(
        [
            len(group)
            for _, group in groups
        ],
        dtype=int,
    )

    if len(groups) > maximum:

        raise ValueError(
            "Sampling limit is smaller than "
            "the number of training strata."
        )

    # Allocate at least one observation to
    # every represented date-speed stratum.

    allocations = np.ones(
        len(groups),
        dtype=int,
    )

    remaining = maximum - len(groups)

    capacity = counts - 1

    if remaining > 0:

        proportional = (
            remaining
            * capacity
            / capacity.sum()
        )

        additional = np.floor(
            proportional
        ).astype(int)

        allocations += additional

        remainder = (
            maximum
            - allocations.sum()
        )

        fractions = (
            proportional - additional
        )

        order = np.argsort(
            -fractions,
            kind="stable",
        )

        for position in order:

            if remainder == 0:
                break

            if (
                allocations[position]
                < counts[position]
            ):

                allocations[position] += 1

                remainder -= 1

    rng = np.random.default_rng(seed)

    selected_indices = []

    for (_, group), n_sample in zip(
        groups,
        allocations,
    ):

        indices = group.index.to_numpy()

        chosen = rng.choice(
            indices,
            size=int(n_sample),
            replace=False,
        )

        selected_indices.extend(
            chosen.tolist()
        )

    sampled = data.loc[
        selected_indices
    ].sort_values(
        ["segment", "timestamp"],
        kind="stable",
    )

    if len(sampled) != maximum:

        raise RuntimeError(
            "Unexpected sampled population size."
        )

    if not sampled.index.is_unique:

        raise RuntimeError(
            "Duplicate sampled observations."
        )

    return sampled

# ============================================================
# 7. FIT INDIVIDUAL REFERENCE
# ============================================================


def fit_vibration_reference(
    training_data,
    model_id,
    target,
    config,
    matched_mask=None,
    fit_upper=True,
):

    require_partition(
        training_data,
        "train",
    )

    eligible = model_eligibility(
        training_data,
        model_id,
        target,
        require_target=True,
    )

    if matched_mask is not None:

        if not matched_mask.index.equals(
            training_data.index
        ):

            raise ValueError(
                "Matched training index mismatch."
            )

        eligible &= matched_mask.fillna(False)


    full_subset = training_data.loc[
        eligible
    ]

    full_training_rows = len(
        full_subset
    )

    subset = stratified_training_sample(
        full_subset,
        config,
    )

    progress = config["fitting"].get(
        "progress",
        {},
    ).get(
        "enabled",
        False,
    )

    if progress:

        print(
            f"  [{target.upper()} | {model_id}] "
            f"Training: {len(subset):,} / "
            f"{full_training_rows:,} rows",
            flush=True,
        )

    X = build_design_matrix(
        subset,
        model_id,
    )

    y = subset[
        f"{target}_transformed"
    ].to_numpy(dtype=float)

    fitting = config["fitting"]


    fit_start = time.perf_counter()

    if progress:

        print(
            "    Fitting median quantile...",
            flush=True,
        )

    median_equation = fit_quantile_equation(
        X,
        y,
        fitting["median_quantile"],
        fitting,
    )

    median_equation["elapsed_seconds"] = (
        time.perf_counter() - fit_start
    )

    if progress:

        print(
            "    Median completed in "
            f"{median_equation['elapsed_seconds']:.2f}s",
            flush=True,
        )

    upper_equation = None

    if fit_upper:

        upper_start = time.perf_counter()

        if progress:

            print(
                "    Fitting upper quantile...",
                flush=True,
            )

        upper_equation = fit_quantile_equation(
            X,
            y,
            fitting["upper_quantile"],
            fitting,
        )

        upper_equation["elapsed_seconds"] = (
            time.perf_counter() - upper_start
        )

        if progress:

            print(
                "    Upper quantile completed in "
                f"{upper_equation['elapsed_seconds']:.2f}s",
                flush=True,
            )

    ranges = {}

    for column in model_input_columns(
        model_id
    ):

        ranges[column] = [
            float(subset[column].min()),
            float(subset[column].max()),
        ]

    median_equation["full_training_rows"] = (
        int(full_training_rows)
    )

    median_equation["sampled_training_rows"] = (
        int(len(subset))
    )

    median_equation["subsampling_applied"] = (
        len(subset) < full_training_rows
    )

    median_equation["full_population_input_ranges"] = {
        column: [
            float(full_subset[column].min()),
            float(full_subset[column].max()),
        ]
        for column in model_input_columns(model_id)
    }

    if upper_equation is not None:

        upper_equation["full_training_rows"] = (
            int(full_training_rows)
        )

        upper_equation["sampled_training_rows"] = (
            int(len(subset))
        )

        upper_equation["subsampling_applied"] = (
            len(subset) < full_training_rows
        )

    return VibrationReferenceModel(
        model_id=model_id,
        target=target,
        transformation_scale=float(
            config["transformation"][
                f"{target}_scale"
            ]
        ),
        terms=list(
            MODEL_TERMS[model_id]
        ),
        median_equation=median_equation,
        upper_equation=upper_equation,
        input_ranges=ranges,
        training_rows=int(len(subset)),
        training_dates=sorted(
            subset["date"].unique().tolist()
        ),
    )


# ============================================================
# 8. CHRONOLOGICAL TRAINING FOLDS
# ============================================================


def chronological_training_folds(
    training_data,
    initial_training_dates=5,
    validation_dates=4,
):

    require_partition(
        training_data,
        "train",
    )

    dates = sorted(
        training_data["date"].unique()
    )

    initial = int(initial_training_dates)

    step = int(validation_dates)

    if initial < 1 or step < 1:

        raise ValueError(
            "Invalid chronological fold sizes."
        )

    if len(dates) <= initial:

        raise ValueError(
            "Insufficient training dates."
        )

    folds = []

    for start in range(
        initial,
        len(dates),
        step,
    ):

        fit_dates = dates[:start]

        validation = dates[
            start:start + step
        ]

        fit_data = training_data.loc[
            training_data["date"].isin(
                fit_dates
            )
        ]

        validation_data = training_data.loc[
            training_data["date"].isin(
                validation
            )
        ]

        if set(
            fit_data["segment"]
        ).intersection(
            validation_data["segment"]
        ):

            raise ValueError(
                "Segment leakage within training folds."
            )

        folds.append(
            (fit_data, validation_data)
        )

    return folds


def date_macro_mae(
    data,
    prediction,
    index,
):

    if len(index) == 0:
        return np.nan

    errors = (
        prediction.loc[
            index,
            "transformed_residual",
        ].abs()
    )

    dates = data.loc[index, "date"]

    return float(
        errors.groupby(dates)
        .mean()
        .mean()
    )


# ============================================================
# 9. TRAINING-ONLY MODEL SELECTION
# ============================================================


def select_vibration_reference(
    training_data,
    target,
    config,
):

    require_partition(
        training_data,
        "train",
    )

    selection = config["selection"]

    candidates = selection[
        "primary_candidates"
    ]

    folds = chronological_training_folds(
        training_data,
        selection["initial_training_dates"],
        selection["validation_dates"],
    )

    records = []

    cached = {}

    failures = set()

    minimum_rows = int(
        selection[
            "minimum_validation_observations"
        ]
    )

    minimum_coverage = float(
        selection[
            "minimum_validation_coverage"
        ]
    )

    # All primary candidates use the same fitting rows.
    # This prevents missing current observations from
    # changing the comparison population.

    for fold_id, (
        fit_data,
        validation_data,
    ) in enumerate(folds, start=1):

        common_fit = pd.Series(
            True,
            index=fit_data.index,
        )

        common_validation = pd.Series(
            True,
            index=validation_data.index,
        )

        for model_id in candidates:

            common_fit &= model_eligibility(
                fit_data,
                model_id,
                target,
            )

            common_validation &= model_eligibility(
                validation_data,
                model_id,
                target,
            )

        denominator = int(
            common_validation.sum()
        )

        cached[fold_id] = {
            "data": validation_data,
            "eligible": common_validation,
            "predictions": {},
        }

        for model_id in candidates:

            record = {
                "target": target,
                "fold": fold_id,
                "model_id": model_id,
                "training_dates": int(
                    fit_data["date"].nunique()
                ),
                "validation_dates": int(
                    validation_data["date"].nunique()
                ),
                "eligible_rows": denominator,
                "status": "failed",
            }

            try:

                model = fit_vibration_reference(
                    fit_data,
                    model_id,
                    target,
                    config,
                    matched_mask=common_fit,
                    fit_upper=False,
                )

                prediction = model.predict(
                    validation_data,
                    allow_extrapolation=False,
                )

                scored = (
                    common_validation
                    & prediction[
                        "residual_available_flag"
                    ]
                )

                scored_rows = int(
                    scored.sum()
                )

                coverage = (
                    scored_rows / denominator
                    if denominator
                    else 0.0
                )

                record.update({
                    "training_rows":
                        model.training_rows,
                    "scored_rows":
                        scored_rows,
                    "coverage":
                        coverage,
                })

                if (
                    scored_rows < minimum_rows
                    or coverage < minimum_coverage
                ):

                    raise ValueError(
                        "Insufficient validation support."
                    )

                cached[fold_id][
                    "predictions"
                ][model_id] = prediction

                record["status"] = "passed"

            except Exception as exc:

                failures.add(model_id)

                record["error"] = str(exc)

            records.append(record)

    survivors = [
        model_id
        for model_id in candidates
        if model_id not in failures
    ]

    if not survivors:

        return None, pd.DataFrame(records), {
            "target": target,
            "status": "no_supported_candidate",
            "selected_model": None,
        }

    # Evaluate every surviving candidate on the
    # intersection of scored validation observations.

    date_errors = {
        model_id: []
        for model_id in survivors
    }

    for fold_id, fold in cached.items():

        validation_data = fold["data"]

        common = fold["eligible"].copy()

        denominator = int(common.sum())

        for model_id in survivors:

            prediction = fold[
                "predictions"
            ][model_id]

            common &= prediction[
                "residual_available_flag"
            ]

        common_index = common[
            common
        ].index

        coverage = (
            len(common_index) / denominator
            if denominator
            else 0.0
        )

        if (
            len(common_index) < minimum_rows
            or coverage < minimum_coverage
        ):

            return None, pd.DataFrame(records), {
                "target": target,
                "status":
                    "insufficient_common_validation_support",
                "selected_model": None,
            }

        for model_id in survivors:

            prediction = fold[
                "predictions"
            ][model_id]

            errors = prediction.loc[
                common_index,
                "transformed_residual",
            ].abs()

            dates = validation_data.loc[
                common_index,
                "date",
            ]

            daily = errors.groupby(
                dates
            ).mean()

            date_errors[model_id].extend(
                daily.tolist()
            )

            for record in records:

                if (
                    record["fold"] == fold_id
                    and record["model_id"] == model_id
                ):

                    record.update({
                        "common_rows":
                            int(len(common_index)),
                        "common_coverage":
                            float(coverage),
                        "date_macro_mae":
                            float(daily.mean()),
                    })

    scores = {
        model_id: float(
            np.mean(errors)
        )
        for model_id, errors in date_errors.items()
    }

    ordered = sorted(
        survivors,
        key=lambda name: (
            len(MODEL_TERMS[name]),
            scores[name],
        ),
    )

    selected = ordered[0]

    minimum_improvement = float(
        selection[
            "minimum_relative_improvement"
        ]
    )

    for candidate in ordered[1:]:

        current_score = scores[selected]

        if current_score <= 0:
            continue

        improvement = (
            current_score - scores[candidate]
        ) / current_score

        if improvement >= minimum_improvement:

            selected = candidate

    common_training = pd.Series(
        True,
        index=training_data.index,
    )

    for model_id in candidates:

        common_training &= model_eligibility(
            training_data,
            model_id,
            target,
        )

    model = fit_vibration_reference(
        training_data,
        selected,
        target,
        config,
        matched_mask=common_training,
        fit_upper=True,
    )

    summary = {
        "target": target,
        "status": "selected",
        "selected_model": selected,
        "candidate_scores": scores,
        "selection_scope": "training_only",
        "equal_validation_date_weighting": True,
        "common_training_support": True,
        "common_validation_support": True,
        "required_relative_improvement":
            minimum_improvement,
        "selection_metric":
            "date_macro_transformed_mae",
    }

    return model, pd.DataFrame(records), summary


# ============================================================
# 10. RESIDUAL CALIBRATION
# ============================================================


def calibrate_vibration_reference(
    model,
    calibration_data,
    config,
):

    require_partition(
        calibration_data,
        "calibration",
    )

    if model.calibration is not None:

        raise RuntimeError(
            "Reference is already calibrated."
        )

    prediction = model.predict(
        calibration_data,
        allow_extrapolation=False,
    )

    calibration = config["calibration"]

    residuals = prediction[
        "transformed_residual"
    ].dropna().to_numpy(dtype=float)

    result = robust_location_scale(
        residuals,
        minimum_observations=int(
            calibration["minimum_observations"]
        ),
        allow_iqr_fallback=bool(
            calibration["allow_iqr_fallback"]
        ),
    )

    result["fit_partition"] = "calibration"

    result["absolute_score_quantiles"] = {}

    result["positive_score_quantiles"] = {}

    if result["valid"]:

        scores = (
            residuals - result["location"]
        ) / result["scale"]

        for q in calibration["quantiles"]:

            q = float(q)

            result[
                "absolute_score_quantiles"
            ][str(q)] = float(
                np.quantile(
                    np.abs(scores),
                    q,
                )
            )

            result[
                "positive_score_quantiles"
            ][str(q)] = float(
                np.quantile(
                    np.maximum(scores, 0),
                    q,
                )
            )

    upper_valid = prediction[
        "upper_score_available_flag"
    ]

    result["upper_scored_rows"] = int(
        upper_valid.sum()
    )

    result["upper_exceedance_rate"] = (
        float(
            prediction.loc[
                upper_valid,
                "upper_exceedance_flag",
            ].mean()
        )
        if upper_valid.any()
        else None
    )

    model.calibration = result

    return result


# ============================================================
# 11. REGRESSION AND QUANTILE METRICS
# ============================================================


def regression_metrics(
    observed,
    expected,
):

    observed = np.asarray(
        observed,
        dtype=float,
    )

    expected = np.asarray(
        expected,
        dtype=float,
    )

    valid = (
        np.isfinite(observed)
        & np.isfinite(expected)
    )

    observed = observed[valid]

    expected = expected[valid]

    if not len(observed):

        return {
            "observations": 0,
            "mae": None,
            "rmse": None,
            "median_absolute_error": None,
            "bias": None,
            "r2": None,
        }

    residual = observed - expected

    denominator = np.sum(
        (
            observed
            - np.mean(observed)
        ) ** 2
    )

    r2 = (
        float(
            1.0
            - np.sum(residual ** 2)
            / denominator
        )
        if denominator > 0
        else None
    )

    return {
        "observations": int(len(observed)),
        "mae": float(
            np.mean(np.abs(residual))
        ),
        "rmse": float(
            np.sqrt(
                np.mean(residual ** 2)
            )
        ),
        "median_absolute_error": float(
            np.median(
                np.abs(residual)
            )
        ),
        "bias": float(
            np.mean(residual)
        ),
        "r2": r2,
    }


def summarize_prediction(
    data,
    prediction,
    model,
):

    physical = regression_metrics(
        prediction["observed"],
        prediction["expected"],
    )

    transformed = regression_metrics(
        prediction["observed_transformed"],
        prediction["expected_transformed"],
    )

    eligible = prediction[
        "input_eligible_flag"
    ]

    residual = prediction[
        "residual_available_flag"
    ]

    upper = prediction[
        "upper_score_available_flag"
    ]

    eligible_target = (
        eligible
        & prediction["target_available_flag"]
    )

    result = {
        "target": model.target,
        "model_id": model.model_id,
        "rows": int(len(data)),
        "operating_eligible_rows": int(
            data["operating_eligible"].sum()
        ),
        "input_eligible_rows": int(
            eligible.sum()
        ),
        "eligible_target_rows": int(
            eligible_target.sum()
        ),
        "prediction_rows": int(
            prediction[
                "prediction_available_flag"
            ].sum()
        ),
        "residual_rows": int(residual.sum()),
        "residual_coverage": (
            float(residual.mean())
            if len(data)
            else None
        ),
        "eligible_residual_coverage": (
            float(
                residual.sum()
                / eligible_target.sum()
            )
            if eligible_target.any()
            else None
        ),
        "extrapolation_rows": int(
            prediction[
                "extrapolation_flag"
            ].fillna(False).sum()
        ),
        "negative_median_rows": int(
            prediction[
                "negative_median_flag"
            ].sum()
        ),
        "quantile_crossing_rows": int(
            prediction[
                "quantile_crossing_flag"
            ].sum()
        ),
        "upper_scored_rows": int(
            upper.sum()
        ),
        "standardized_rows": int(
            prediction[
                "standardized_available_flag"
            ].sum()
        ),
        "upper_exceedance_rate": (
            float(
                prediction.loc[
                    upper,
                    "upper_exceedance_flag",
                ].mean()
            )
            if upper.any()
            else None
        ),
        "upper_pinball_loss": (
            float(
                np.mean(
                    pinball_loss(
                        prediction.loc[
                            upper,
                            "observed_transformed",
                        ],
                        prediction.loc[
                            upper,
                            "upper_transformed",
                        ],
                        model.upper_equation[
                            "quantile"
                        ],
                    )
                )
            )
            if upper.any()
            and model.upper_equation is not None
            else None
        ),
        "date_macro_transformed_mae": (
            date_macro_mae(
                data,
                prediction,
                residual[residual].index,
            )
            if residual.any()
            else None
        ),
    }

    result.update({
        f"physical_{key}": value
        for key, value in physical.items()
    })

    result.update({
        f"transformed_{key}": value
        for key, value in transformed.items()
    })

    return result


def evaluate_vibration_reference(
    model,
    data,
):

    prediction = model.predict(
        data,
        allow_extrapolation=False,
    )

    records = []

    for partition in PARTITIONS:

        subset = data.loc[
            data["partition"].eq(partition)
        ]

        record = summarize_prediction(
            subset,
            prediction.loc[subset.index],
            model,
        )

        record["partition"] = partition

        records.append(record)

    return prediction, pd.DataFrame(records)


# ============================================================
# 12. MATCHED-TRAINING ABLATION
# ============================================================


def fit_matched_reference_pair(
    training_data,
    control_id,
    extended_id,
    target,
    config,
):

    require_partition(
        training_data,
        "train",
    )

    common = (
        model_eligibility(
            training_data,
            control_id,
            target,
        )
        & model_eligibility(
            training_data,
            extended_id,
            target,
        )
    )

    control = fit_vibration_reference(
        training_data,
        control_id,
        target,
        config,
        matched_mask=common,
    )

    extended = fit_vibration_reference(
        training_data,
        extended_id,
        target,
        config,
        matched_mask=common,
    )

    if (
        control.training_rows
        != extended.training_rows
    ):

        raise RuntimeError(
            "Matched training support mismatch."
        )

    return control, extended


def compare_reference_pair(
    data,
    control_prediction,
    extended_prediction,
    target,
    control_id,
    extended_id,
):

    if not (
        data.index.equals(
            control_prediction.index
        )
        and data.index.equals(
            extended_prediction.index
        )
    ):

        raise ValueError(
            "Comparison index mismatch."
        )

    records = []

    for partition in PARTITIONS:

        partition_mask = (
            data["partition"].eq(partition)
        )

        populations = {
            "all_common": pd.Series(
                True,
                index=data.index,
            ),
            "vision_positive":
                data["vision"].gt(0),
            "vision_empty":
                data["vision"].eq(0),
            "near_zero_tension":
                data["tension"].gt(0)
                & data["tension"].lt(0.1),
            "intermediate_tension":
                data["tension"].ge(0.1)
                & data["tension"].lt(1.5),
            "elevated_tension":
                data["tension"].ge(1.5),
        }

        for population, mask in (
            populations.items()
        ):

            common = (
                partition_mask
                & mask
                & control_prediction[
                    "residual_available_flag"
                ]
                & extended_prediction[
                    "residual_available_flag"
                ]
            )

            index = common[common].index

            control_mae = (
                float(
                    control_prediction.loc[
                        index,
                        "transformed_residual",
                    ].abs().mean()
                )
                if len(index)
                else None
            )

            extended_mae = (
                float(
                    extended_prediction.loc[
                        index,
                        "transformed_residual",
                    ].abs().mean()
                )
                if len(index)
                else None
            )

            improvement = (
                100.0
                * (
                    1.0
                    - extended_mae / control_mae
                )
                if control_mae is not None
                and control_mae > 0
                else None
            )

            common_upper = (
                common
                & control_prediction[
                    "upper_score_available_flag"
                ]
                & extended_prediction[
                    "upper_score_available_flag"
                ]
            )

            upper_index = common_upper[
                common_upper
            ].index

            records.append({
                "target": target,
                "control_model": control_id,
                "extended_model": extended_id,
                "partition": partition,
                "population": population,
                "common_rows": int(len(index)),
                "common_dates": int(
                    data.loc[
                        index,
                        "date",
                    ].nunique()
                ),
                "control_transformed_mae":
                    control_mae,
                "extended_transformed_mae":
                    extended_mae,
                "relative_improvement_pct":
                    improvement,
                "common_upper_rows":
                    int(len(upper_index)),
                "control_upper_exceedance_rate": (
                    float(
                        control_prediction.loc[
                            upper_index,
                            "upper_exceedance_flag",
                        ].mean()
                    )
                    if len(upper_index)
                    else None
                ),
                "extended_upper_exceedance_rate": (
                    float(
                        extended_prediction.loc[
                            upper_index,
                            "upper_exceedance_flag",
                        ].mean()
                    )
                    if len(upper_index)
                    else None
                ),
            })

    return pd.DataFrame(records)


# ============================================================
# 13. PREDICTION INTEGRITY
# ============================================================


def validate_prediction_integrity(
    data,
    prediction,
    model,
):

    numeric = prediction.select_dtypes(
        include=[np.number]
    )

    residual_available = prediction[
        "residual_available_flag"
    ]

    expected_residual = (
        prediction["observed_transformed"]
        - prediction["expected_transformed"]
    )

    residual_consistent = np.allclose(
        prediction.loc[
            residual_available,
            "transformed_residual",
        ],
        expected_residual.loc[
            residual_available
        ],
        equal_nan=True,
    )

    unsupported = (
        prediction[
            "extrapolation_flag"
        ].fillna(False)
        & prediction[
            "prediction_available_flag"
        ]
    )

    invalid_upper = (
        prediction["upper_transformed"]
        < prediction["expected_transformed"]
    )

    result = {
        "target": model.target,
        "model_id": model.model_id,
        "input_rows": int(len(data)),
        "output_rows": int(len(prediction)),
        "row_conservation":
            len(data) == len(prediction),
        "index_preserved":
            data.index.equals(prediction.index),
        "residual_consistency":
            bool(residual_consistent),
        "infinite_values": int(
            np.isinf(
                numeric.to_numpy(dtype=float)
            ).sum()
        ),
        "negative_predictions": int(
            prediction["expected"].lt(0).sum()
            + prediction["upper_expected"].lt(0).sum()
        ),
        "unsupported_predictions": int(
            unsupported.sum()
        ),
        "unresolved_quantile_crossings": int(
            invalid_upper.sum()
        ),
        "crossings_abstained": int(
            prediction[
                "quantile_crossing_flag"
            ].sum()
        ),
        "residual_without_target": int(
            (
                residual_available
                & ~prediction[
                    "target_available_flag"
                ]
            ).sum()
        ),
    }

    result["passed"] = bool(
        result["row_conservation"]
        and result["index_preserved"]
        and result["residual_consistency"]
        and result["infinite_values"] == 0
        and result["negative_predictions"] == 0
        and result["unsupported_predictions"] == 0
        and result["unresolved_quantile_crossings"] == 0
        and result["residual_without_target"] == 0
    )

    if not result["passed"]:

        raise RuntimeError(
            f"Prediction integrity failed: {result}"
        )

    return result