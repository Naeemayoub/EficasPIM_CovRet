
"""
Vision-conditioned operational reference modelling.

Controlled comparisons:
    VC0: physical reference
    VC1: physical + product presence
    VC2: physical + detection count
    VC3: physical + supported product classes
    VC4: physical + detection count + distance

No synthetic detections, failure labels, or future inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd


PARTITIONS = (
    "train",
    "calibration",
    "evaluation",
)

CANDIDATES = (
    "VC1",
    "VC2",
    "VC3",
    "VC4",
)

CLASS_COLUMNS = (
    "whitebox",
    "greenbox",
    "redbox",
    "other",
)

PHYSICAL_TERMS = {
    "current": (
        "frequency_scaled",
        "frequency_squared",
    ),
    "encoder": (
        "speed_scaled",
    ),
    "tension": (
        "speed_scaled",
        "current",
    ),
    "fatigue": (
        "speed_scaled",
        "speed_squared",
        "current",
    ),
    "impact": (
        "speed_scaled",
        "speed_squared",
        "current",
    ),
}

TARGET_UNITS = {
    "current": "A",
    "encoder": "RPM",
    "tension": "N",
    "fatigue": "m/s",
    "impact": "m/s^2",
}


# ============================================================
# 1. GENERAL UTILITIES
# ============================================================

def finite_numeric(series):

    values = pd.to_numeric(
        series,
        errors="coerce",
    ).astype(float)

    return values.where(np.isfinite(values))


def require_partition(data, expected):

    if data.empty:
        raise ValueError("Empty partition.")

    actual = set(data["partition"].unique())

    if actual != {expected}:
        raise ValueError(
            f"Expected {expected}; received {actual}"
        )


def weighted_median(values, weights):

    values = np.asarray(values, dtype=float)

    weights = np.asarray(weights, dtype=float)

    valid = (
        np.isfinite(values)
        & np.isfinite(weights)
        & (weights > 0)
    )

    values = values[valid]
    weights = weights[valid]

    if len(values) == 0:
        raise ValueError("Empty weighted median.")

    order = np.argsort(values, kind="stable")

    values = values[order]
    weights = weights[order]

    cumulative = np.cumsum(weights)

    position = np.searchsorted(
        cumulative,
        0.5 * cumulative[-1],
        side="left",
    )

    return float(values[position])


def regression_metrics(y, prediction):

    y = np.asarray(y, dtype=float)

    prediction = np.asarray(
        prediction,
        dtype=float,
    )

    valid = (
        np.isfinite(y)
        & np.isfinite(prediction)
    )

    y = y[valid]
    prediction = prediction[valid]

    if len(y) == 0:

        return {
            "scored_rows": 0,
            "mae": np.nan,
            "rmse": np.nan,
            "median_absolute_error": np.nan,
            "bias": np.nan,
            "r2": np.nan,
        }

    residual = y - prediction

    denominator = np.sum(
        (y - y.mean()) ** 2
    )

    return {
        "scored_rows": int(len(y)),
        "mae": float(
            np.mean(np.abs(residual))
        ),
        "rmse": float(
            np.sqrt(np.mean(residual ** 2))
        ),
        "median_absolute_error": float(
            np.median(np.abs(residual))
        ),
        "bias": float(np.mean(residual)),
        "r2": (
            float(
                1.0
                - np.sum(residual ** 2)
                / denominator
            )
            if denominator > 0
            else np.nan
        ),
    }


# ============================================================
# 2. CAUSAL DATA PREPARATION
# ============================================================

def prepare_vision_reference_data(raw, config):

    columns = config["columns"]

    missing = [
        name for name in columns.values()
        if name not in raw.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    for name in (
        "speed",
        "frequency",
        "current",
        "encoder",
        "tension",
        "fatigue",
        "impact",
    ):

        if not columns[name].endswith("_valid"):

            raise ValueError(
                f"Noncausal sensor source: {columns[name]}"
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
        utc=True,
        errors="raise",
    ).dt.strftime("%Y-%m-%d")

    keys = [
        "segment",
        "timestamp",
        "date",
        "partition",
    ]

    if data[keys].isna().any().any():
        raise ValueError("Missing temporal keys.")

    if data.duplicated(
        ["segment", "timestamp"]
    ).any():
        raise ValueError("Duplicate temporal keys.")

    if not set(data["partition"]).issubset(PARTITIONS):
        raise ValueError("Unknown reference partition.")

    if not data["timestamp"].dt.strftime(
        "%Y-%m-%d"
    ).eq(data["date"]).all():
        raise ValueError("Acquisition date mismatch.")

    for key in ("segment", "date"):

        if data.groupby(key)[
            "partition"
        ].nunique().gt(1).any():

            raise ValueError(
                f"Partition overlap by {key}."
            )

    bounds = data.groupby("partition")[
        "timestamp"
    ].agg(["min", "max"])

    present = [
        p for p in PARTITIONS
        if p in bounds.index
    ]

    for left, right in zip(
        present,
        present[1:],
    ):

        if bounds.loc[left, "max"] >= (
            bounds.loc[right, "min"]
        ):

            raise ValueError(
                "Nonchronological reference partitions."
            )

    operating = config["operating_conditions"]

    dt = float(
        operating["sampling_interval_seconds"]
    )

    expected_availability = (
        data["timestamp"]
        + pd.to_timedelta(dt, unit="s")
    )

    if not data["availability_timestamp"].eq(
        expected_availability
    ).all():

        raise ValueError(
            "Invalid availability timestamps."
        )

    data = data.sort_values(
        ["segment", "timestamp"],
        kind="stable",
    ).reset_index(drop=True)

    numeric_columns = (
        "speed",
        "frequency",
        "current",
        "encoder",
        "tension",
        "fatigue",
        "impact",
        "count",
        "whitebox",
        "greenbox",
        "redbox",
        "other",
        "distance",
    )

    for column in numeric_columns:

        data[column] = finite_numeric(
            data[column]
        )

    for column in (
        "current",
        "fatigue",
        "impact",
    ):

        data[column] = data[column].where(
            data[column].ge(0)
        )

    data["tension"] = data["tension"].where(
        data["tension"].gt(0)
    )

    # --------------------------------------------------------
    # Vision validity
    # --------------------------------------------------------

    available = (
        data["vision_available"]
        .astype("boolean")
        .fillna(False)
    )

    valid_count = (
        data["count"].notna()
        & data["count"].ge(0)
        & data["count"].mod(1).eq(0)
    )

    data["vision_count_invalid_flag"] = (
        available & ~valid_count
    )

    data["vision_count_available"] = (
        available & valid_count
    )

    data["count"] = data["count"].where(
        data["vision_count_available"]
    )

    data["presence"] = (
        data["count"].gt(0).astype(float)
    ).where(
        data["vision_count_available"]
    )

    data["vision_state"] = np.select(
        [
            ~data["vision_count_available"],
            data["count"].eq(0),
        ],
        [
            "unavailable",
            "empty",
        ],
        default="positive",
    )

    # Validate product class counts.

    class_valid = pd.Series(
        True,
        index=data.index,
    )

    for column in CLASS_COLUMNS:

        valid = (
            data[column].notna()
            & data[column].ge(0)
            & data[column].mod(1).eq(0)
        )

        class_valid &= valid

    class_sum = data[
        list(CLASS_COLUMNS)
    ].sum(
        axis=1,
        min_count=len(CLASS_COLUMNS),
    )

    class_valid &= class_sum.eq(
        data["count"]
    )

    data["vision_class_available"] = (
        data["vision_count_available"]
        & class_valid
    )

    for column in CLASS_COLUMNS:

        data[column] = data[column].where(
            data["vision_class_available"]
        )

    # Structural zero distance for valid empty frames.
    # This is not a measured physical distance.

    positive_distance_valid = (
        data["presence"].eq(1)
        & data["distance"].notna()
        & data["distance"].ge(0)
    )

    data["vision_distance_available"] = (
        data["vision_count_available"]
        & (
            data["presence"].eq(0)
            | positive_distance_valid
        )
    )

    distance_scale = float(
        config["transformations"][
            "distance_scale_mm"
        ]
    )

    if distance_scale <= 0:
        raise ValueError("Invalid distance scale.")

    data["distance_gated"] = (
        data["distance"] / distance_scale
    ).where(
        positive_distance_valid
    )

    data.loc[
        data["presence"].eq(0),
        "distance_gated",
    ] = 0.0

    # --------------------------------------------------------
    # Causal operating conditions
    # --------------------------------------------------------

    group = data.groupby(
        "segment",
        sort=False,
    )

    previous_speed = group["speed"].shift(1)

    previous_time = group["timestamp"].shift(1)

    elapsed = (
        data["timestamp"] - previous_time
    ).dt.total_seconds()

    adjacent = elapsed.eq(dt)

    gradient = (
        data["speed"] - previous_speed
    ) / dt

    data["speed_gradient"] = gradient.where(
        adjacent
        & data["speed"].notna()
        & previous_speed.notna()
    )

    minimum_speed = float(
        operating["minimum_motor_speed_rpm"]
    )

    maximum_gradient = float(
        operating["maximum_speed_gradient_rpm_s"]
    )

    data["steady_forward"] = (
        data["speed"].gt(minimum_speed)
        & previous_speed.gt(minimum_speed)
        & data["speed_gradient"].abs().lt(
            maximum_gradient
        )
        & adjacent
    )

    speed_scale = float(
        config["transformations"][
            "speed_scale_rpm"
        ]
    )

    frequency_scale = float(
        config["transformations"][
            "frequency_scale_hz"
        ]
    )

    if speed_scale <= 0 or frequency_scale <= 0:
        raise ValueError("Invalid physical scaling.")

    data["speed_scaled"] = (
        data["speed"].abs() / speed_scale
    )

    data["speed_squared"] = (
        data["speed_scaled"] ** 2
    )

    data["frequency_scaled"] = (
        data["frequency"] / frequency_scale
    )

    data["frequency_squared"] = (
        data["frequency_scaled"] ** 2
    )

    return data


# ============================================================
# 3. PRODUCT CLASS SUPPORT
# ============================================================

def identify_supported_classes(train, config):

    require_partition(train, "train")

    minimum_rows = int(
        config["fitting"][
            "minimum_class_observations"
        ]
    )

    minimum_dates = int(
        config["fitting"][
            "minimum_class_dates"
        ]
    )

    supported = []
    records = []

    for column in CLASS_COLUMNS:

        positive = train[
            column
        ].gt(0)

        rows = int(positive.sum())

        dates = int(
            train.loc[positive, "date"].nunique()
        )

        accepted = (
            rows >= minimum_rows
            and dates >= minimum_dates
            and train[column].nunique() > 1
        )

        if accepted:
            supported.append(column)

        records.append({
            "class": column,
            "positive_rows": rows,
            "positive_dates": dates,
            "supported": accepted,
        })

    return tuple(supported), records


def vision_terms(candidate, supported_classes=()):

    if candidate == "VC1":
        return ("presence",)

    if candidate == "VC2":
        return ("count",)

    if candidate == "VC3":

        if not supported_classes:
            raise ValueError(
                "No supported product classes."
            )

        return tuple(supported_classes)

    if candidate == "VC4":
        return ("count", "distance_gated")

    if candidate == "VC0":
        return ()

    raise ValueError(
        f"Unknown candidate: {candidate}"
    )


# ============================================================
# 4. MATCHED ELIGIBILITY
# ============================================================

def physical_eligibility(
    data,
    target,
    config,
    require_target=False,
):

    mask = data["steady_forward"].copy()

    for column in PHYSICAL_TERMS[target]:

        mask &= np.isfinite(
            data[column].to_numpy(dtype=float)
        )

    if target == "current":

        mask &= data["frequency"].ge(
            float(
                config["operating_conditions"][
                    "minimum_frequency_hz"
                ]
            )
        )

    if require_target:

        mask &= data[target].notna()

        # Encoder standstill remains eligible.
        # The target does not gate prediction.

    return mask


def comparison_eligibility(
    data,
    target,
    candidate,
    config,
    supported_classes=(),
    require_target=False,
):

    mask = physical_eligibility(
        data,
        target,
        config,
        require_target=require_target,
    )

    mask &= data["vision_count_available"]

    if candidate == "VC3":

        mask &= data["vision_class_available"]

        # Abstain when a frame contains a class
        # that was unsupported during training.

        unsupported = [
            column for column in CLASS_COLUMNS
            if column not in supported_classes
        ]

        if unsupported:

            mask &= data[unsupported].sum(
                axis=1,
                min_count=len(unsupported),
            ).eq(0)

    elif candidate == "VC4":

        mask &= data["vision_distance_available"]

    for column in vision_terms(
        candidate,
        supported_classes,
    ):

        mask &= data[column].notna()

    return mask


def prepare_comparison_population(
    train,
    target,
    candidate,
    config,
):

    require_partition(train, "train")

    physical = physical_eligibility(
        train,
        target,
        config,
        require_target=True,
    )

    classes = ()
    class_records = []

    if candidate == "VC3":

        class_population = train.loc[
            physical
            & train["vision_class_available"]
        ]

        classes, class_records = (
            identify_supported_classes(
                class_population,
                config,
            )
        )

    eligible = comparison_eligibility(
        train,
        target,
        candidate,
        config,
        supported_classes=classes,
        require_target=True,
    )

    population = train.loc[eligible].copy()

    fitting = config["fitting"]

    minimum = int(
        fitting["minimum_training_observations"]
    )

    if len(population) < minimum:
        raise ValueError(
            "Insufficient matched training rows."
        )

    positive = population[
        "presence"
    ].eq(1)

    positive_rows = int(positive.sum())

    positive_dates = int(
        population.loc[
            positive,
            "date",
        ].nunique()
    )

    if positive_rows < int(
        fitting["minimum_positive_observations"]
    ):

        raise ValueError(
            "Insufficient positive training observations."
        )

    if positive_dates < int(
        fitting["minimum_positive_dates"]
    ):

        raise ValueError(
            "Insufficient positive training dates."
        )

    if not population["presence"].eq(0).any():

        raise ValueError(
            "No valid empty training observations."
        )

    return population, classes, class_records


# ============================================================
# 5. STRATIFIED SAMPLING
# ============================================================

def stratified_matched_sample(population, config):

    require_partition(population, "train")

    settings = config["fitting"]

    maximum = int(
        settings["maximum_training_observations"]
    )

    seed = int(settings["random_seed"])

    if maximum <= 0:
        raise ValueError("Invalid sampling limit.")

    if len(population) <= maximum:

        sampled = population.copy()

        sampled["_sampling_weight"] = 1.0

        return sampled

    width = float(
        settings["speed_band_width_rpm"]
    )

    fraction = float(
        settings["positive_sampling_fraction"]
    )

    if width <= 0 or not 0 < fraction < 1:
        raise ValueError("Invalid sampling settings.")

    working = population.copy()

    working["_speed_band"] = np.floor(
        working["speed"].abs() / width
    ).astype(int)

    positive = working["presence"].eq(1)

    positive_count = int(positive.sum())

    negative_count = len(working) - positive_count

    positive_budget = min(
        positive_count,
        max(
            int(round(maximum * fraction)),
            maximum - negative_count,
        ),
    )

    negative_budget = maximum - positive_budget

    rng = np.random.default_rng(seed)

    sampled_groups = []

    for state, budget in (
        (1, positive_budget),
        (0, negative_budget),
    ):

        subset = working.loc[
            working["presence"].eq(state)
        ]

        groups = list(
            subset.groupby(
                ["date", "_speed_band"],
                sort=True,
            )
        )

        if not groups:
            continue

        counts = np.asarray(
            [len(group) for _, group in groups],
            dtype=int,
        )

        if budget < len(groups):

            raise ValueError(
                "Sampling budget below number of strata."
            )

        if budget > counts.sum():

            raise ValueError(
                "Sampling budget exceeds population."
            )

        allocation = np.ones(
            len(groups),
            dtype=int,
        )

        remaining = budget - len(groups)

        capacity = counts - 1

        if remaining > 0:

            proportional = (
                remaining
                * capacity
                / capacity.sum()
            )

            extra = np.floor(
                proportional
            ).astype(int)

            allocation += extra

            remainder = budget - allocation.sum()

            order = np.argsort(
                -(proportional - extra),
                kind="stable",
            )

            for position in order:

                if remainder == 0:
                    break

                if allocation[position] < counts[position]:

                    allocation[position] += 1

                    remainder -= 1

        for (_, group), n in zip(
            groups,
            allocation,
        ):

            indices = rng.choice(
                group.index.to_numpy(),
                size=int(n),
                replace=False,
            )

            sampled = group.loc[indices].copy()

            # Inverse inclusion probability.
            sampled["_sampling_weight"] = (
                len(group) / int(n)
            )

            sampled_groups.append(sampled)

    result = pd.concat(
        sampled_groups,
        axis=0,
    ).sort_index()

    if len(result) != maximum:

        raise RuntimeError(
            "Sampling count mismatch."
        )

    if not result.index.is_unique:

        raise RuntimeError(
            "Duplicate sampled observations."
        )

    if not np.isclose(
        result["_sampling_weight"].sum(),
        len(population),
    ):

        raise RuntimeError(
            "Sampling weight conservation failed."
        )

    return result


# ============================================================
# 6. TARGET TRANSFORMATIONS
# ============================================================

def transform_target(values, target, config):

    values = np.asarray(values, dtype=float)

    if target in ("fatigue", "impact"):

        scale = float(
            config["transformations"][
                f"{target}_scale"
            ]
        )

        if scale <= 0:
            raise ValueError("Invalid target scale.")

        return np.log1p(values / scale)

    return values


def inverse_target(values, target, config):

    values = np.asarray(values, dtype=float)

    if target in ("fatigue", "impact"):

        scale = float(
            config["transformations"][
                f"{target}_scale"
            ]
        )

        with np.errstate(over="ignore"):

            return scale * np.expm1(values)

    return values


# ============================================================
# 7. ROBUST REGRESSION
# ============================================================

def design_matrix(data, terms):

    arrays = [
        np.ones(len(data))
    ]

    arrays.extend(
        data[column].to_numpy(dtype=float)
        for column in terms
    )

    return np.column_stack(arrays)


def weighted_ridge_solution(
    X,
    y,
    weights,
    penalty,
):

    weights = np.asarray(
        weights,
        dtype=float,
    )

    weights = weights / weights.mean()

    root = np.sqrt(weights)

    Xw = X * root[:, None]

    yw = y * root

    regularization = np.eye(
        X.shape[1]
    ) * np.sqrt(
        penalty * len(y)
    )

    # Do not penalize the intercept.
    regularization[0, 0] = 0.0

    augmented_X = np.vstack(
        [Xw, regularization]
    )

    augmented_y = np.r_[
        yw,
        np.zeros(X.shape[1]),
    ]

    return np.linalg.lstsq(
        augmented_X,
        augmented_y,
        rcond=None,
    )[0]


def fit_robust_irls(X, y, weights, config):

    settings = config["fitting"]

    weights = np.asarray(
        weights,
        dtype=float,
    )

    if (
        not np.isfinite(X).all()
        or not np.isfinite(y).all()
        or not np.isfinite(weights).all()
        or np.any(weights <= 0)
    ):

        raise ValueError(
            "Invalid robust regression inputs."
        )

    scale = np.sqrt(
        np.average(
            X ** 2,
            axis=0,
            weights=weights,
        )
    )

    if np.any(scale <= 0):

        raise ValueError(
            "Constant zero design column."
        )

    Xs = X / scale

    rank = int(
        np.linalg.matrix_rank(Xs)
    )

    condition = float(
        np.linalg.cond(Xs)
    )

    penalty = float(
        settings["ridge_penalty"]
    )

    if penalty < 0:
        raise ValueError("Negative ridge penalty.")

    beta = weighted_ridge_solution(
        Xs,
        y,
        weights,
        penalty,
    )

    residual = y - Xs @ beta

    center = weighted_median(
        residual,
        weights,
    )

    robust_scale = 1.4826 * weighted_median(
        np.abs(residual - center),
        weights,
    )

    # Optimization scale fallback only.
    # This is not residual calibration.

    scale_method = "weighted_mad"

    if robust_scale <= 0:

        robust_scale = float(
            np.sqrt(
                np.average(
                    residual ** 2,
                    weights=weights,
                )
            )
        )

        scale_method = "weighted_rms_fallback"

    if robust_scale <= 0:

        return beta / scale, {
            "converged": True,
            "iterations": 0,
            "matrix_rank": rank,
            "design_columns": int(X.shape[1]),
            "condition_number": condition,
            "optimization_scale": 0.0,
            "optimization_scale_method":
                "exact_solution",
        }

    delta = float(
        settings["huber_delta"]
    )

    maximum = int(
        settings["maximum_iterations"]
    )

    tolerance = float(
        settings["convergence_tolerance"]
    )

    if delta <= 0 or maximum <= 0 or tolerance <= 0:

        raise ValueError(
            "Invalid IRLS settings."
        )

    threshold = delta * robust_scale

    converged = False

    for iteration in range(1, maximum + 1):

        residual = y - Xs @ beta

        absolute = np.abs(residual)

        robust_weights = np.ones(
            len(y),
            dtype=float,
        )

        large = absolute > threshold

        robust_weights[large] = (
            threshold / absolute[large]
        )

        combined_weights = (
            weights * robust_weights
        )

        updated = weighted_ridge_solution(
            Xs,
            y,
            combined_weights,
            penalty,
        )

        change = np.linalg.norm(
            updated - beta
        )

        reference = max(
            1.0,
            np.linalg.norm(beta),
        )

        beta = updated

        if change <= tolerance * reference:

            converged = True

            break

    return beta / scale, {
        "converged": converged,
        "iterations": int(iteration),
        "matrix_rank": rank,
        "design_columns": int(X.shape[1]),
        "condition_number": condition,
        "optimization_scale": float(
            robust_scale
        ),
        "optimization_scale_method":
            scale_method,
    }


# ============================================================
# 8. MODEL CONTAINER
# ============================================================

@dataclass(frozen=True)
class VisionReferenceModel:

    target: str

    model_id: str

    comparison_id: str

    terms: tuple

    coefficients: tuple

    supported_classes: tuple

    full_training_rows: int

    sampled_training_rows: int

    full_positive_rows: int

    sampled_positive_rows: int

    training_dates: tuple

    input_support: dict

    diagnostics: dict

    def to_dict(self):

        return asdict(self)

    @classmethod
    def from_dict(cls, payload):

        values = dict(payload)

        for column in (
            "terms",
            "coefficients",
            "supported_classes",
            "training_dates",
        ):

            values[column] = tuple(
                values[column]
            )

        return cls(**values)


# ============================================================
# 9. MATCHED MODEL FITTING
# ============================================================

def fit_matched_reference_pair(
    train,
    target,
    candidate,
    config,
):

    require_partition(train, "train")

    population, classes, class_records = (
        prepare_comparison_population(
            train,
            target,
            candidate,
            config,
        )
    )

    sampled = stratified_matched_sample(
        population,
        config,
    )

    physical = PHYSICAL_TERMS[target]

    additional = vision_terms(
        candidate,
        classes,
    )

    all_terms = physical + additional

    # Both models use the same sampled rows,
    # target values, and inverse sampling weights.

    y = transform_target(
        sampled[target],
        target,
        config,
    )

    weights = sampled[
        "_sampling_weight"
    ].to_numpy(dtype=float)

    # Common marginal support includes the
    # candidate's visual variables.

    support = {
        column: [
            float(sampled[column].min()),
            float(sampled[column].max()),
        ]
        for column in all_terms
    }

    models = {}

    for model_id, terms in (
        ("VC0", physical),
        (candidate, all_terms),
    ):

        X = design_matrix(
            sampled,
            terms,
        )

        coefficients, diagnostics = (
            fit_robust_irls(
                X,
                y,
                weights,
                config,
            )
        )

        if not diagnostics["converged"]:

            raise RuntimeError(
                f"{model_id} did not converge."
            )

        models[model_id] = VisionReferenceModel(
            target=target,
            model_id=model_id,
            comparison_id=candidate,
            terms=tuple(terms),
            coefficients=tuple(
                float(value)
                for value in coefficients
            ),
            supported_classes=classes,
            full_training_rows=int(
                len(population)
            ),
            sampled_training_rows=int(
                len(sampled)
            ),
            full_positive_rows=int(
                population["presence"].eq(1).sum()
            ),
            sampled_positive_rows=int(
                sampled["presence"].eq(1).sum()
            ),
            training_dates=tuple(
                sorted(sampled["date"].unique())
            ),
            input_support=support,
            diagnostics=diagnostics,
        )

    sampling_report = {
        "target": target,
        "comparison_id": candidate,
        "full_training_rows": int(
            len(population)
        ),
        "sampled_training_rows": int(
            len(sampled)
        ),
        "full_positive_rows": int(
            population["presence"].eq(1).sum()
        ),
        "sampled_positive_rows": int(
            sampled["presence"].eq(1).sum()
        ),
        "sampling_weight_sum": float(
            sampled["_sampling_weight"].sum()
        ),
        "matched_training_rows": True,
        "matched_sampling_weights": True,
    }

    return (
        models["VC0"],
        models[candidate],
        sampling_report,
        class_records,
    )


# ============================================================
# 10. PREDICTION
# ============================================================

def predict_vision_reference(
    model,
    data,
    config,
):

    eligible = comparison_eligibility(
        data,
        model.target,
        model.comparison_id,
        config,
        supported_classes=model.supported_classes,
        require_target=False,
    )

    extrapolation = pd.Series(
        pd.NA,
        index=data.index,
        dtype="boolean",
    )

    extrapolation.loc[eligible] = False

    for column, bounds in (
        model.input_support.items()
    ):

        lower, upper = bounds

        outside = (
            data[column].lt(lower)
            | data[column].gt(upper)
        )

        extrapolation.loc[
            eligible & outside
        ] = True

    supported = (
        eligible
        & ~extrapolation.fillna(False)
    )

    expected = pd.Series(
        np.nan,
        index=data.index,
        dtype=float,
    )

    subset = data.loc[supported]

    if not subset.empty:

        X = design_matrix(
            subset,
            model.terms,
        )

        transformed = X @ np.asarray(
            model.coefficients
        )

        values = inverse_target(
            transformed,
            model.target,
            config,
        )

        # Invalid physical predictions are not
        # silently clipped to zero.

        valid = np.isfinite(values)

        if model.target == "tension":

            valid &= values > 0

        else:

            valid &= values >= 0

        expected.loc[supported] = np.where(
            valid,
            values,
            np.nan,
        )

    target_available = data[
        model.target
    ].notna()

    residual = (
        data[model.target] - expected
    ).where(
        target_available
    )

    return pd.DataFrame({
        "expected": expected,
        "residual": residual,
        "absolute_residual": residual.abs(),
        "input_eligible_flag": eligible,
        "target_available_flag": target_available,
        "prediction_available_flag":
            expected.notna(),
        "residual_available_flag":
            residual.notna(),
        "extrapolation_flag":
            extrapolation,
        "invalid_prediction_flag":
            supported & expected.isna(),
    }, index=data.index)


# ============================================================
# 11. MATCHED COMPARISONS
# ============================================================

def compare_reference_pair(
    data,
    baseline,
    candidate,
    target,
    group_mask=None,
):

    if not (
        data.index.equals(baseline.index)
        and data.index.equals(candidate.index)
    ):

        raise ValueError(
            "Prediction index mismatch."
        )

    common = (
        baseline["residual_available_flag"]
        & candidate["residual_available_flag"]
    )

    if group_mask is not None:

        if not group_mask.index.equals(data.index):

            raise ValueError(
                "Group mask index mismatch."
            )

        common &= group_mask.fillna(False)

    actual = data.loc[
        common,
        target,
    ]

    base_metrics = regression_metrics(
        actual,
        baseline.loc[common, "expected"],
    )

    candidate_metrics = regression_metrics(
        actual,
        candidate.loc[common, "expected"],
    )

    denominator = base_metrics["mae"]

    improvement = (
        100.0 * (
            denominator
            - candidate_metrics["mae"]
        ) / denominator
        if np.isfinite(denominator)
        and denominator > 0
        else np.nan
    )

    return {
        "common_rows": int(common.sum()),
        "common_dates": int(
            data.loc[common, "date"].nunique()
        ),
        "positive_rows": int(
            (
                common
                & data["presence"].eq(1)
            ).sum()
        ),
        "baseline_mae": base_metrics["mae"],
        "candidate_mae": candidate_metrics["mae"],
        "baseline_rmse": base_metrics["rmse"],
        "candidate_rmse": candidate_metrics["rmse"],
        "baseline_bias": base_metrics["bias"],
        "candidate_bias": candidate_metrics["bias"],
        "relative_mae_improvement_pct":
            float(improvement),
    }


def comparison_groups(data):

    groups = {
        "all": pd.Series(
            True,
            index=data.index,
        ),
        "positive": data["presence"].eq(1),
        "empty": data["presence"].eq(0),
    }

    for column in CLASS_COLUMNS:

        groups[f"class_{column}"] = (
            data[column].gt(0)
        )

    return groups


# ============================================================
# 12. CHRONOLOGICAL VALIDATION
# ============================================================

def create_expanding_folds(train, config):

    require_partition(train, "train")

    settings = config["model_selection"]

    dates = sorted(train["date"].unique())

    initial = int(
        settings["minimum_training_dates"]
    )

    number = int(
        settings["expanding_window_folds"]
    )

    if len(dates) < initial + number:

        raise ValueError(
            "Insufficient dates for expanding folds."
        )

    blocks = np.array_split(
        dates[initial:],
        number,
    )

    folds = []

    for fold_id, block in enumerate(
        blocks,
        start=1,
    ):

        fitting = train.loc[
            train["date"].lt(block[0])
        ]

        validation = train.loc[
            train["date"].isin(block)
        ]

        if fitting["timestamp"].max() >= (
            validation["timestamp"].min()
        ):

            raise RuntimeError(
                "Chronological fold overlap."
            )

        if set(fitting["segment"]) & set(
            validation["segment"]
        ):

            raise RuntimeError(
                "Segment leakage."
            )

        folds.append(
            (fold_id, fitting, validation)
        )

    return folds


def validate_vision_candidate(
    train,
    target,
    candidate,
    config,
):

    require_partition(train, "train")

    settings = config["model_selection"]

    records = []

    positive_daily_base = []
    positive_daily_candidate = []

    overall_daily_base = []
    overall_daily_candidate = []

    positive_dates = set()

    valid_folds = 0
    positive_folds = 0

    folds = create_expanding_folds(
        train,
        config,
    )

    for fold_id, fitting, validation in folds:

        try:

            base, model, sampling, _ = (
                fit_matched_reference_pair(
                    fitting,
                    target,
                    candidate,
                    config,
                )
            )

            base_prediction = (
                predict_vision_reference(
                    base,
                    validation,
                    config,
                )
            )

            prediction = predict_vision_reference(
                model,
                validation,
                config,
            )

            eligible = comparison_eligibility(
                validation,
                target,
                candidate,
                config,
                supported_classes=(
                    model.supported_classes
                ),
                require_target=True,
            )

            common = (
                eligible
                & base_prediction[
                    "residual_available_flag"
                ]
                & prediction[
                    "residual_available_flag"
                ]
            )

            denominator = int(eligible.sum())

            coverage = (
                common.sum() / denominator
                if denominator
                else 0.0
            )

            if common.sum() < int(
                settings[
                    "minimum_validation_observations"
                ]
            ):

                raise ValueError(
                    "Insufficient validation rows."
                )

            if coverage < float(
                settings[
                    "minimum_validation_coverage"
                ]
            ):

                raise ValueError(
                    "Insufficient validation coverage."
                )

            valid_folds += 1

            positive = (
                common
                & validation["presence"].eq(1)
            )

            positive_eligible = (
                eligible
                & validation["presence"].eq(1)
            )

            positive_denominator = int(
                positive_eligible.sum()
            )

            positive_coverage = (
                positive.sum()
                / positive_denominator
                if positive_denominator
                else 0.0
            )

            positive_supported = (
                positive.sum() >= int(
                    settings[
                        "minimum_validation_positive_observations"
                    ]
                )
                and positive_coverage >= float(
                    settings[
                        "minimum_validation_coverage"
                    ]
                )
            )

            for group_name, mask in (
                ("all", common),
                ("positive", positive),
            ):

                result = compare_reference_pair(
                    validation,
                    base_prediction,
                    prediction,
                    target,
                    group_mask=mask,
                )

                records.append({
                    "target": target,
                    "comparison_id": candidate,
                    "fold": fold_id,
                    "group": group_name,
                    "status": "scored",
                    "coverage": float(
                        coverage
                        if group_name == "all"
                        else positive_coverage
                    ),
                    "positive_support_sufficient":
                        positive_supported,
                    **result,
                })

            base_daily = (
                base_prediction.loc[
                    common,
                    "absolute_residual",
                ].groupby(
                    validation.loc[common, "date"]
                ).mean()
            )

            candidate_daily = (
                prediction.loc[
                    common,
                    "absolute_residual",
                ].groupby(
                    validation.loc[common, "date"]
                ).mean()
            )

            overall_daily_base.extend(
                base_daily.tolist()
            )

            overall_daily_candidate.extend(
                candidate_daily.tolist()
            )

            if positive_supported:

                positive_folds += 1

                positive_dates.update(
                    validation.loc[
                        positive,
                        "date",
                    ].unique()
                )

                positive_daily_base.extend(
                    base_prediction.loc[
                        positive,
                        "absolute_residual",
                    ].groupby(
                        validation.loc[
                            positive,
                            "date",
                        ]
                    ).mean().tolist()
                )

                positive_daily_candidate.extend(
                    prediction.loc[
                        positive,
                        "absolute_residual",
                    ].groupby(
                        validation.loc[
                            positive,
                            "date",
                        ]
                    ).mean().tolist()
                )

        except (
            ValueError,
            RuntimeError,
            np.linalg.LinAlgError,
        ) as error:

            records.append({
                "target": target,
                "comparison_id": candidate,
                "fold": fold_id,
                "status": "failed",
                "reason": str(error),
            })

    def mean_or_nan(values):

        return (
            float(np.mean(values))
            if values
            else np.nan
        )

    overall_base = mean_or_nan(
        overall_daily_base
    )

    overall_model = mean_or_nan(
        overall_daily_candidate
    )

    positive_base = mean_or_nan(
        positive_daily_base
    )

    positive_model = mean_or_nan(
        positive_daily_candidate
    )

    overall_gain = (
        (overall_base - overall_model)
        / overall_base
        if overall_base > 0
        else np.nan
    )

    positive_gain = (
        (positive_base - positive_model)
        / positive_base
        if positive_base > 0
        else np.nan
    )

    sufficient = (
        valid_folds == len(folds)
        and positive_folds == len(folds)
        and len(positive_dates) >= int(
            settings[
                "minimum_validation_positive_dates"
            ]
        )
    )

    accepted = bool(
        sufficient
        and np.isfinite(overall_gain)
        and np.isfinite(positive_gain)
        and positive_gain >= float(
            settings[
                "relative_positive_mae_improvement_required"
            ]
        )
        and overall_gain >= -float(
            settings[
                "maximum_overall_mae_deterioration"
            ]
        )
    )

    summary = {
        "target": target,
        "comparison_id": candidate,
        "total_folds": len(folds),
        "valid_folds": valid_folds,
        "positive_supported_folds":
            positive_folds,
        "positive_validation_dates":
            len(positive_dates),
        "overall_baseline_macro_mae":
            overall_base,
        "overall_candidate_macro_mae":
            overall_model,
        "positive_baseline_macro_mae":
            positive_base,
        "positive_candidate_macro_mae":
            positive_model,
        "overall_relative_improvement":
            overall_gain,
        "positive_relative_improvement":
            positive_gain,
        "validation_support_sufficient":
            sufficient,
        "validation_accepted":
            accepted,
        "selection_scope":
            "training_only",
    }

    return pd.DataFrame(records), summary


def select_vision_candidate(summaries):

    # Predefined preference order:
    # presence, count, class, distance.
    #
    # Choose the first candidate that satisfies
    # the complete validation criteria.
    #
    # Do not rank unmatched candidate populations
    # by raw MAE.

    for candidate in CANDIDATES:

        for summary in summaries:

            if (
                summary["comparison_id"] == candidate
                and summary["validation_accepted"]
            ):

                return candidate

    return "VC0"


# ============================================================
# 13. CALIBRATION
# ============================================================

def calibrate_residuals(
    data,
    predictions,
    config,
):

    require_partition(data, "calibration")

    if not data.index.equals(
        predictions.index
    ):

        raise ValueError(
            "Calibration index mismatch."
        )

    residual = predictions[
        "residual"
    ].dropna().to_numpy(dtype=float)

    result = {
        "observations": int(len(residual)),
        "center": None,
        "scale": None,
        "method": None,
        "status": "insufficient_observations",
    }

    minimum = int(
        config["calibration"][
            "minimum_observations"
        ]
    )

    if len(residual) < minimum:
        return result

    center = float(
        np.median(residual)
    )

    scale = 1.4826 * float(
        np.median(
            np.abs(residual - center)
        )
    )

    method = "mad"

    if scale <= 0 and config[
        "calibration"
    ].get("allow_iqr_fallback", True):

        q25, q75 = np.quantile(
            residual,
            [0.25, 0.75],
        )

        scale = float(
            (q75 - q25) / 1.349
        )

        method = "iqr"

    result["center"] = center

    if not np.isfinite(scale) or scale <= 0:

        result["status"] = "zero_scale"

        result["method"] = "zero_scale"

        return result

    standardized = (
        residual - center
    ) / scale

    result.update({
        "scale": scale,
        "method": method,
        "status": "calibrated",
        "absolute_z_q95": float(
            np.quantile(
                np.abs(standardized),
                0.95,
            )
        ),
        "absolute_z_q99": float(
            np.quantile(
                np.abs(standardized),
                0.99,
            )
        ),
    })

    return result


def apply_calibration(
    predictions,
    calibration,
):

    result = predictions.copy()

    result["standardized_residual"] = np.nan

    if calibration["status"] == "calibrated":

        result["standardized_residual"] = (
            result["residual"]
            - calibration["center"]
        ) / calibration["scale"]

    result["absolute_standardized_residual"] = (
        result["standardized_residual"].abs()
    )

    result["standardized_residual_available_flag"] = (
        result["standardized_residual"].notna()
    )

    return result


# ============================================================
# 14. INTEGRITY
# ============================================================

def verify_predictions(
    data,
    predictions,
    target,
):

    if not data.index.equals(
        predictions.index
    ):

        raise RuntimeError(
            "Prediction index mismatch."
        )

    scored = predictions[
        "residual_available_flag"
    ]

    expected_residual = (
        data[target] - predictions["expected"]
    )

    consistency_errors = int(
        (
            ~np.isclose(
                expected_residual.loc[scored],
                predictions.loc[
                    scored,
                    "residual",
                ],
                rtol=1e-10,
                atol=1e-10,
            )
        ).sum()
    )

    unsupported = (
        predictions["extrapolation_flag"]
        .fillna(False)
        & predictions[
            "prediction_available_flag"
        ]
    )

    unavailable_vision = (
        ~data["vision_count_available"]
        & predictions[
            "prediction_available_flag"
        ]
    )

    missing_target = (
        scored
        & data[target].isna()
    )

    numeric = predictions.select_dtypes(
        include=[np.number]
    )

    infinite_values = int(
        np.isinf(
            numeric.to_numpy(dtype=float)
        ).sum()
    )

    result = {
        "row_count_preserved":
            len(data) == len(predictions),
        "index_preserved": True,
        "residual_consistency_errors":
            consistency_errors,
        "unsupported_predictions":
            int(unsupported.sum()),
        "predictions_without_vision":
            int(unavailable_vision.sum()),
        "residuals_without_target":
            int(missing_target.sum()),
        "infinite_values":
            infinite_values,
    }

    result["passed"] = bool(
        result["row_count_preserved"]
        and consistency_errors == 0
        and not unsupported.any()
        and not unavailable_vision.any()
        and not missing_target.any()
        and infinite_values == 0
    )

    if not result["passed"]:

        raise RuntimeError(
            f"Prediction integrity failure: {result}"
        )

    return result