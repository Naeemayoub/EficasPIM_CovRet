
"""
Physics-informed thermal reference modelling.

Models:
    TH0: persistence
    TH1: static ambient offset
    TH2: static current-dependent equilibrium
    TH3: static current/speed equilibrium
    TH4: dynamic current-dependent thermal model
    TH5: dynamic current/speed thermal model
    TH6: dynamic quadratic-speed thermal model

All reference fitting uses the training partition.
Residual calibration uses the calibration partition.
Forecasts use inputs available at the forecast origin.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from scipy.optimize import least_squares


MODEL_IDS = (
    "TH0", "TH1", "TH2", "TH3",
    "TH4", "TH5", "TH6",
)

STATIC_MODELS = ("TH1", "TH2", "TH3")
DYNAMIC_MODELS = ("TH4", "TH5", "TH6")

PARTITIONS = (
    "train",
    "calibration",
    "evaluation",
)

MODEL_TERMS = {
    "TH0": (),
    "TH1": ("intercept",),
    "TH2": ("intercept", "current_squared"),
    "TH3": (
        "intercept",
        "current_squared",
        "omega_scaled",
    ),
    "TH4": ("intercept", "current_squared"),
    "TH5": (
        "intercept",
        "current_squared",
        "omega_scaled",
    ),
    "TH6": (
        "intercept",
        "current_squared",
        "omega_scaled",
        "omega_squared_scaled",
    ),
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


def regression_metrics(y, prediction):

    y = np.asarray(y, dtype=float)
    prediction = np.asarray(prediction, dtype=float)

    valid = (
        np.isfinite(y)
        & np.isfinite(prediction)
    )

    y = y[valid]
    prediction = prediction[valid]

    if len(y) == 0:
        return {
            "scored_rows": 0,
            "mae_c": np.nan,
            "rmse_c": np.nan,
            "median_absolute_error_c": np.nan,
            "bias_c": np.nan,
            "r2": np.nan,
        }

    residual = y - prediction

    denominator = np.sum(
        (y - y.mean()) ** 2
    )

    r2 = (
        1.0 - np.sum(residual ** 2) / denominator
        if denominator > 0
        else np.nan
    )

    return {
        "scored_rows": int(len(y)),
        "mae_c": float(np.mean(np.abs(residual))),
        "rmse_c": float(
            np.sqrt(np.mean(residual ** 2))
        ),
        "median_absolute_error_c": float(
            np.median(np.abs(residual))
        ),
        "bias_c": float(np.mean(residual)),
        "r2": float(r2),
    }


# ============================================================
# 2. DATA PREPARATION
# ============================================================

def prepare_thermal_reference_data(raw, config):

    columns = config["columns"]

    missing = [
        name for name in columns.values()
        if name not in raw.columns
    ]

    if missing:
        raise ValueError(
            f"Missing thermal columns: {missing}"
        )

    for name in (
        "internal",
        "vibration",
        "ambient",
        "current",
        "speed",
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

    if data[
        ["timestamp", "segment", "date", "partition"]
    ].isna().any().any():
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

    dt = float(
        config["temporal"]["sampling_interval_seconds"]
    )

    expected_availability = (
        data["timestamp"]
        + pd.to_timedelta(dt, unit="s")
    )

    if not data["availability_timestamp"].eq(
        expected_availability
    ).all():
        raise ValueError("Invalid availability timestamps.")

    for key in ("segment", "date"):

        if data.groupby(key)["partition"].nunique().gt(1).any():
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

    for left, right in zip(present, present[1:]):

        if bounds.loc[left, "max"] >= bounds.loc[right, "min"]:
            raise ValueError("Nonchronological partitions.")

    data = data.sort_values(
        ["segment", "timestamp"],
        kind="stable",
    ).reset_index(drop=True)

    for target in ("internal", "vibration", "ambient"):

        values = finite_numeric(data[target])

        data[target] = values.where(
            values.ne(0)
        )

    data["current"] = finite_numeric(
        data["current"]
    )

    data["current"] = data["current"].where(
        data["current"].ge(0)
    )

    data["speed"] = finite_numeric(data["speed"])

    data["speed_abs"] = data["speed"].abs()

    data["omega_abs"] = (
        data["speed_abs"] * 2.0 * np.pi / 60.0
    )

    speed_scale = float(
        config["fitting"]["speed_scaling_rad_s"]
    )

    if speed_scale <= 0:
        raise ValueError("Invalid speed scaling.")

    data["omega_scaled"] = (
        data["omega_abs"] / speed_scale
    )

    data["omega_squared_scaled"] = (
        data["omega_scaled"] ** 2
    )

    data["current_squared"] = (
        data["current"] ** 2
    )

    data["operating_state"] = np.select(
        [
            data["speed_abs"].isna(),
            data["speed_abs"].le(5.0),
        ],
        [
            "unknown",
            "stopped",
        ],
        default="running",
    )

    return data


# ============================================================
# 3. FORECAST ORIGIN / TARGET PAIRS
# ============================================================

def build_forecast_pairs(
    data,
    target,
    horizon_seconds,
    config,
):

    if target not in ("internal", "vibration"):
        raise ValueError(f"Unknown target: {target}")

    dt = float(
        config["temporal"]["sampling_interval_seconds"]
    )

    horizon = float(horizon_seconds)

    if horizon <= 0 or not np.isclose(
        horizon / dt,
        round(horizon / dt),
    ):
        raise ValueError("Invalid prediction horizon.")

    keys = ["segment", "partition", "timestamp"]

    future = data[
        keys + [target, "availability_timestamp"]
    ].copy()

    future = future.rename(
        columns={
            target: "future_temperature",
            "availability_timestamp":
                "target_available_timestamp",
        }
    )

    future["target_timestamp"] = future["timestamp"]

    # Align future observations with their forecast origins.
    future["timestamp"] = (
        future["timestamp"]
        - pd.to_timedelta(horizon, unit="s")
    )

    pairs = data.merge(
        future,
        on=keys,
        how="left",
        validate="one_to_one",
        sort=False,
    )

    pairs["origin_temperature"] = pairs[target]

    pairs["horizon_seconds"] = horizon

    pairs["origin_available_flag"] = (
        pairs["origin_temperature"].notna()
    )

    pairs["target_available_flag"] = (
        pairs["future_temperature"].notna()
        & pairs["target_timestamp"].notna()
    )

    pairs["target"] = target

    # No future current, speed or ambient values
    # are included in the prediction inputs.

    if len(pairs) != len(data):
        raise RuntimeError("Forecast pair row loss.")

    if not pairs[keys].equals(
        data[keys].reset_index(drop=True)
    ):
        raise RuntimeError("Forecast pair key mismatch.")

    available = pairs["target_timestamp"].notna()

    elapsed = (
        pairs.loc[available, "target_timestamp"]
        - pairs.loc[available, "timestamp"]
    ).dt.total_seconds()

    if not elapsed.eq(horizon).all():
        raise RuntimeError("Incorrect forecast alignment.")

    return pairs


# ============================================================
# 4. MODEL DESIGN
# ============================================================

def model_input_columns(model_id):

    if model_id == "TH0":
        return ["origin_temperature"]

    inputs = ["ambient"]

    terms = MODEL_TERMS[model_id]

    inputs.extend(
        term for term in terms
        if term != "intercept"
    )

    if model_id in DYNAMIC_MODELS:
        inputs.append("origin_temperature")

    return inputs


def build_design_matrix(data, model_id):

    terms = MODEL_TERMS[model_id]

    if not terms:
        return np.empty((len(data), 0))

    arrays = []

    for term in terms:

        if term == "intercept":
            arrays.append(np.ones(len(data)))

        else:
            arrays.append(
                data[term].to_numpy(dtype=float)
            )

    return np.column_stack(arrays)


def model_eligibility(
    pairs,
    model_id,
    require_target=False,
):

    # All candidates use a measured origin temperature.
    mask = pairs["origin_available_flag"].copy()

    for column in model_input_columns(model_id):

        mask &= np.isfinite(
            pairs[column].to_numpy(dtype=float)
        )

    if require_target:
        mask &= pairs["target_available_flag"]

    return mask


def common_eligibility(
    pairs,
    require_target=True,
):

    return model_eligibility(
        pairs,
        "TH6",
        require_target=require_target,
    )


# ============================================================
# 5. EXACT THERMAL TRANSITION
# ============================================================

def exact_thermal_transition(
    origin_temperature,
    ambient,
    equilibrium_rise,
    cooling_coefficient,
    horizon_seconds,
):

    k = float(cooling_coefficient)

    if not np.isfinite(k) or k <= 0:
        raise ValueError(
            "Cooling coefficient must be positive."
        )

    horizon = np.asarray(
        horizon_seconds,
        dtype=float,
    )

    if np.any(horizon < 0):
        raise ValueError("Negative forecast horizon.")

    equilibrium = (
        np.asarray(ambient, dtype=float)
        + np.asarray(equilibrium_rise, dtype=float)
    )

    origin = np.asarray(
        origin_temperature,
        dtype=float,
    )

    # Numerically stable equivalent of:
    # equilibrium + (origin-equilibrium)*exp(-k*h)

    response = -np.expm1(-k * horizon)

    return origin + (
        equilibrium - origin
    ) * response


# ============================================================
# 6. DETERMINISTIC TRAINING SAMPLING
# ============================================================

def stratified_training_sample(data, config):

    require_partition(data, "train")

    maximum = int(
        config["fitting"]["maximum_training_observations"]
    )

    seed = int(
        config["fitting"]["random_seed"]
    )

    if maximum <= 0:
        raise ValueError("Invalid sampling limit.")

    if len(data) <= maximum:
        return data.copy()

    if not data.index.is_unique:
        raise ValueError("Nonunique training index.")

    working = data.copy()

    working["_speed_band"] = np.floor(
        working["speed_abs"] / 100.0
    ).astype(int)

    groups = list(
        working.groupby(
            ["date", "_speed_band"],
            sort=True,
        )
    )

    counts = np.asarray(
        [len(group) for _, group in groups],
        dtype=int,
    )

    if len(groups) > maximum:
        raise ValueError(
            "Sampling limit below number of strata."
        )

    allocation = np.ones(
        len(groups),
        dtype=int,
    )

    remaining = maximum - len(groups)
    capacity = counts - 1

    if remaining > 0:

        proportional = (
            remaining * capacity / capacity.sum()
        )

        additional = np.floor(
            proportional
        ).astype(int)

        allocation += additional

        remainder = maximum - allocation.sum()

        order = np.argsort(
            -(proportional - additional),
            kind="stable",
        )

        for position in order:

            if remainder == 0:
                break

            if allocation[position] < counts[position]:

                allocation[position] += 1
                remainder -= 1

    rng = np.random.default_rng(seed)

    selected = []

    for (_, group), n in zip(groups, allocation):

        selected.extend(
            rng.choice(
                group.index.to_numpy(),
                size=int(n),
                replace=False,
            ).tolist()
        )

    sampled = data.loc[selected].sort_values(
        ["segment", "timestamp"],
        kind="stable",
    )

    if len(sampled) != maximum:
        raise RuntimeError("Sampling count mismatch.")

    return sampled


# ============================================================
# 7. REFERENCE MODEL CONTAINER
# ============================================================

@dataclass(frozen=True)
class ThermalReferenceModel:

    model_id: str

    target: str

    parameter_names: tuple

    coefficients: tuple

    cooling_coefficient_s_inv: float | None

    thermal_time_constant_seconds: float | None

    training_horizon_seconds: int

    full_training_rows: int

    sampled_training_rows: int

    training_dates: tuple

    input_support: dict

    matrix_rank: int

    condition_number: float

    converged: bool

    function_evaluations: int

    optimization_cost: float

    cooling_bound_active: bool

    training_metrics: dict

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, payload):

        values = dict(payload)

        for key in (
            "parameter_names",
            "coefficients",
            "training_dates",
        ):
            values[key] = tuple(values[key])

        return cls(**values)


# ============================================================
# 8. MODEL FITTING
# ============================================================

def fit_thermal_reference(
    pairs,
    model_id,
    target,
    config,
    matched_mask=None,
):

    require_partition(pairs, "train")

    if model_id not in MODEL_IDS:
        raise ValueError(f"Unknown model: {model_id}")

    fitting = config["fitting"]

    eligible = model_eligibility(
        pairs,
        model_id,
        require_target=True,
    )

    if matched_mask is not None:

        if not matched_mask.index.equals(pairs.index):
            raise ValueError("Misaligned matched mask.")

        eligible &= matched_mask.fillna(False)

    full = pairs.loc[eligible].copy()

    minimum = int(
        fitting["minimum_training_observations"]
    )

    if len(full) < minimum:
        raise ValueError("Insufficient training observations.")

    # Persistence has no fitted parameters.
    # TH1 is inexpensive and uses the full population.

    if model_id in ("TH0", "TH1"):
        sampled = full

    else:
        sampled = stratified_training_sample(
            full,
            config,
        )

    if len(sampled) < minimum:
        raise ValueError("Insufficient sampled observations.")

    horizons = sampled["horizon_seconds"].unique()

    if len(horizons) != 1:
        raise ValueError("Mixed fitting horizons.")

    horizon = int(horizons[0])

    X = build_design_matrix(sampled, model_id)

    y = sampled["future_temperature"].to_numpy(
        dtype=float
    )

    origin = sampled["origin_temperature"].to_numpy(
        dtype=float
    )

    ambient = sampled["ambient"].to_numpy(
        dtype=float
    )

    coefficients = np.empty(0)
    cooling = None
    rank = 0
    condition = 1.0
    evaluations = 0
    cost = 0.0
    bound_active = False

    max_rise = float(
        fitting["maximum_equilibrium_rise_c"]
    )

    if model_id == "TH0":

        prediction = origin

    elif model_id == "TH1":

        offset = np.clip(
            np.median(y - ambient),
            0.0,
            max_rise,
        )

        coefficients = np.array([offset])

        prediction = ambient + offset

        rank = 1

    else:

        scale = np.sqrt(
            np.mean(X ** 2, axis=0)
        )

        if np.any(scale <= 0):
            raise ValueError("Zero design-column scale.")

        Xs = X / scale

        rank = int(np.linalg.matrix_rank(Xs))

        condition = float(np.linalg.cond(Xs))

        if rank != X.shape[1]:
            raise ValueError("Rank-deficient thermal design.")

        if not np.isfinite(condition) or condition > 1e6:
            raise ValueError("Ill-conditioned thermal design.")

        # Coefficients parameterize equilibrium
        # temperature rise, rather than heat flow.
        # This improves numerical conditioning.

        initial = np.linalg.lstsq(
            Xs,
            y - ambient,
            rcond=None,
        )[0]

        upper = max_rise * scale

        initial = np.clip(
            initial,
            0.0,
            upper,
        )

        loss_scale = float(
            fitting["robust_loss_scale_c"]
        )

        huber_scale = (
            loss_scale
            * float(fitting["huber_delta"])
        )

        max_nfev = int(
            fitting["maximum_function_evaluations"]
        )

        if model_id in STATIC_MODELS:

            def residual_function(parameters):
                return ambient + Xs @ parameters - y

            def jacobian(parameters):
                return Xs

            result = least_squares(
                residual_function,
                x0=initial,
                jac=jacobian,
                bounds=(
                    np.zeros(X.shape[1]),
                    upper,
                ),
                loss="huber",
                f_scale=huber_scale,
                max_nfev=max_nfev,
            )

            if not result.success:
                raise RuntimeError(
                    f"{model_id} failed to converge."
                )

            coefficients = result.x / scale

            prediction = ambient + X @ coefficients

            evaluations = int(result.nfev)

            cost = float(result.cost)

        else:

            k_min = float(
                fitting["minimum_cooling_coefficient_s_inv"]
            )

            k_max = float(
                fitting["maximum_cooling_coefficient_s_inv"]
            )

            if not 0 < k_min < k_max:
                raise ValueError("Invalid cooling bounds.")

            lower_bounds = np.r_[
                np.zeros(X.shape[1]),
                np.log(k_min),
            ]

            upper_bounds = np.r_[
                upper,
                np.log(k_max),
            ]

            def residual_function(parameters):

                equilibrium_rise = (
                    Xs @ parameters[:-1]
                )

                k = np.exp(parameters[-1])

                predicted = exact_thermal_transition(
                    origin,
                    ambient,
                    equilibrium_rise,
                    k,
                    horizon,
                )

                return predicted - y

            def jacobian(parameters):

                k = np.exp(parameters[-1])

                decay = np.exp(-k * horizon)

                response = -np.expm1(-k * horizon)

                equilibrium = (
                    ambient
                    + Xs @ parameters[:-1]
                )

                coefficient_jacobian = (
                    Xs * response
                )

                log_k_jacobian = (
                    (equilibrium - origin)
                    * decay
                    * k
                    * horizon
                )

                return np.column_stack(
                    [
                        coefficient_jacobian,
                        log_k_jacobian,
                    ]
                )

            results = []

            for tau in fitting[
                "initial_time_constants_seconds"
            ]:

                initial_k = np.clip(
                    1.0 / float(tau),
                    k_min,
                    k_max,
                )

                x0 = np.r_[
                    initial,
                    np.log(initial_k),
                ]

                result = least_squares(
                    residual_function,
                    x0=x0,
                    jac=jacobian,
                    bounds=(
                        lower_bounds,
                        upper_bounds,
                    ),
                    loss="huber",
                    f_scale=huber_scale,
                    max_nfev=max_nfev,
                )

                evaluations += int(result.nfev)

                if result.success:
                    results.append(result)

            if not results:
                raise RuntimeError(
                    f"{model_id} failed all initializations."
                )

            result = min(
                results,
                key=lambda item: item.cost,
            )

            coefficients = result.x[:-1] / scale

            cooling = float(np.exp(result.x[-1]))

            bound_active = bool(
                result.active_mask[-1] != 0
                or np.isclose(
                    cooling,
                    k_min,
                    rtol=0.01,
                    atol=0,
                )
                or np.isclose(
                    cooling,
                    k_max,
                    rtol=0.01,
                    atol=0,
                )
            )

            prediction = exact_thermal_transition(
                origin,
                ambient,
                X @ coefficients,
                cooling,
                horizon,
            )

            cost = float(result.cost)

    support = {
        column: [
            float(sampled[column].min()),
            float(sampled[column].max()),
        ]
        for column in model_input_columns(model_id)
    }

    # Persistence is not a fitted input-response model.
    # It does not require learned temperature bounds.
    if model_id == "TH0":
        support = {}

    model = ThermalReferenceModel(
        model_id=model_id,
        target=target,
        parameter_names=MODEL_TERMS[model_id],
        coefficients=tuple(
            float(value) for value in coefficients
        ),
        cooling_coefficient_s_inv=cooling,
        thermal_time_constant_seconds=(
            1.0 / cooling
            if cooling is not None
            else None
        ),
        training_horizon_seconds=horizon,
        full_training_rows=int(len(full)),
        sampled_training_rows=int(len(sampled)),
        training_dates=tuple(
            sorted(sampled["date"].unique())
        ),
        input_support=support,
        matrix_rank=rank,
        condition_number=condition,
        converged=True,
        function_evaluations=evaluations,
        optimization_cost=cost,
        cooling_bound_active=bound_active,
        training_metrics=regression_metrics(
            y,
            prediction,
        ),
    )

    return model


# ============================================================
# 9. PREDICTION AND EXTRAPOLATION
# ============================================================

def predict_thermal_reference(
    model,
    pairs,
    config,
):

    if not pairs["target"].eq(model.target).all():
        raise ValueError("Prediction target mismatch.")

    eligible = model_eligibility(
        pairs,
        model.model_id,
    )

    extrapolation = pd.Series(
        pd.NA,
        index=pairs.index,
        dtype="boolean",
    )

    extrapolation.loc[eligible] = False

    for column, bounds in model.input_support.items():

        lower, upper = bounds

        outside = (
            pairs[column].lt(lower)
            | pairs[column].gt(upper)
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
        index=pairs.index,
        dtype=float,
    )

    subset = pairs.loc[supported]

    if not subset.empty:

        if model.model_id == "TH0":

            values = subset[
                "origin_temperature"
            ].to_numpy(dtype=float)

        else:

            X = build_design_matrix(
                subset,
                model.model_id,
            )

            equilibrium_rise = (
                X @ np.asarray(model.coefficients)
            )

            ambient = subset[
                "ambient"
            ].to_numpy(dtype=float)

            if model.model_id in STATIC_MODELS:

                values = ambient + equilibrium_rise

            else:

                values = exact_thermal_transition(
                    subset["origin_temperature"],
                    ambient,
                    equilibrium_rise,
                    model.cooling_coefficient_s_inv,
                    subset["horizon_seconds"],
                )

            max_rise = float(
                config["fitting"][
                    "maximum_equilibrium_rise_c"
                ]
            )

            invalid_equilibrium = (
                (equilibrium_rise < 0)
                | (equilibrium_rise > max_rise)
            )

            values = np.where(
                invalid_equilibrium,
                np.nan,
                values,
            )

        expected.loc[supported] = values

    invalid_prediction = (
        supported & ~np.isfinite(expected)
    )

    expected = expected.where(
        np.isfinite(expected)
    )

    residual = (
        pairs["future_temperature"] - expected
    ).where(
        pairs["target_available_flag"]
    )

    return pd.DataFrame(
        {
            "expected_temperature_c": expected,
            "residual_c": residual,
            "absolute_residual_c": residual.abs(),
            "input_eligible_flag": eligible,
            "target_available_flag":
                pairs["target_available_flag"],
            "prediction_available_flag":
                expected.notna(),
            "residual_available_flag":
                residual.notna(),
            "extrapolation_flag":
                extrapolation,
            "invalid_prediction_flag":
                invalid_prediction,
        },
        index=pairs.index,
    )


# ============================================================
# 10. CHRONOLOGICAL MODEL SELECTION
# ============================================================

def create_expanding_folds(train, config):

    require_partition(train, "train")

    selection = config["model_selection"]

    dates = sorted(train["date"].unique())

    initial = int(
        selection["minimum_training_dates"]
    )

    number = int(
        selection["expanding_window_folds"]
    )

    if len(dates) < initial + number:
        raise ValueError(
            "Insufficient dates for chronological folds."
        )

    validation_blocks = np.array_split(
        dates[initial:],
        number,
    )

    folds = []

    for fold_id, block in enumerate(
        validation_blocks,
        start=1,
    ):

        fit_dates = [
            date for date in dates
            if date < block[0]
        ]

        fitting = train[
            train["date"].isin(fit_dates)
        ]

        validation = train[
            train["date"].isin(block)
        ]

        if fitting["timestamp"].max() >= (
            validation["timestamp"].min()
        ):
            raise RuntimeError("Chronological fold overlap.")

        if set(fitting["segment"]) & set(
            validation["segment"]
        ):
            raise RuntimeError("Segment leakage.")

        folds.append(
            (fold_id, fitting, validation)
        )

    return folds


def select_thermal_reference(
    train_pairs,
    target,
    config,
):

    require_partition(train_pairs, "train")

    settings = config["model_selection"]

    folds = create_expanding_folds(
        train_pairs,
        config,
    )

    minimum = int(
        settings["minimum_validation_observations"]
    )

    minimum_coverage = float(
        settings["minimum_validation_coverage"]
    )

    improvement_required = float(
        settings["relative_improvement_required"]
    )

    records = []
    predictions_by_fold = {}
    failed_models = set()

    for fold_id, fitting, validation in folds:

        train_mask = common_eligibility(fitting)

        validation_mask = common_eligibility(validation)

        fold_predictions = {}

        for model_id in MODEL_IDS:

            print(
                f"  [{target.upper()} | "
                f"fold {fold_id} | {model_id}]",
                flush=True,
            )

            try:

                model = fit_thermal_reference(
                    fitting,
                    model_id,
                    target,
                    config,
                    matched_mask=train_mask,
                )

                prediction = predict_thermal_reference(
                    model,
                    validation,
                    config,
                )

                scored = (
                    validation_mask
                    & prediction["residual_available_flag"]
                )

                denominator = int(validation_mask.sum())

                coverage = (
                    scored.sum() / denominator
                    if denominator
                    else 0.0
                )

                if scored.sum() < minimum:
                    raise ValueError(
                        "Insufficient validation support."
                    )

                if coverage < minimum_coverage:
                    raise ValueError(
                        "Insufficient validation coverage."
                    )

                fold_predictions[model_id] = prediction

                records.append({
                    "target": target,
                    "fold": fold_id,
                    "model_id": model_id,
                    "status": "fitted",
                    "full_training_rows":
                        model.full_training_rows,
                    "sampled_training_rows":
                        model.sampled_training_rows,
                    "validation_rows": int(scored.sum()),
                    "validation_coverage": float(coverage),
                    "cooling_bound_active":
                        model.cooling_bound_active,
                })

            except (
                ValueError,
                RuntimeError,
                np.linalg.LinAlgError,
            ) as error:

                failed_models.add(model_id)

                records.append({
                    "target": target,
                    "fold": fold_id,
                    "model_id": model_id,
                    "status": "failed",
                    "reason": str(error),
                })

        predictions_by_fold[fold_id] = (
            validation,
            validation_mask,
            fold_predictions,
        )

    candidates = [
        model_id for model_id in MODEL_IDS
        if model_id not in failed_models
    ]

    if "TH0" not in candidates:
        raise RuntimeError(
            "Persistence baseline validation failed."
        )

    # Compare surviving candidates on identical rows.
    # If intersection coverage is insufficient, remove
    # the candidate with the lowest marginal coverage.

    while True:

        common_sets = {}
        inadequate = False

        for fold_id, payload in predictions_by_fold.items():

            validation, eligible, predictions = payload

            common = eligible.copy()

            for model_id in candidates:

                common &= predictions[model_id][
                    "residual_available_flag"
                ]

            denominator = int(eligible.sum())

            coverage = (
                common.sum() / denominator
                if denominator
                else 0.0
            )

            if (
                common.sum() < minimum
                or coverage < minimum_coverage
            ):
                inadequate = True

            common_sets[fold_id] = common

        if not inadequate:
            break

        removable = [
            model_id for model_id in candidates
            if model_id != "TH0"
        ]

        if not removable:
            raise RuntimeError(
                "Insufficient common validation support."
            )

        def marginal_coverage(model_id):

            values = []

            for validation, eligible, predictions in (
                predictions_by_fold.values()
            ):

                denominator = int(eligible.sum())

                scored = (
                    eligible
                    & predictions[model_id][
                        "residual_available_flag"
                    ]
                )

                values.append(
                    scored.sum() / denominator
                    if denominator
                    else 0.0
                )

            return min(values)

        removed = min(
            removable,
            key=marginal_coverage,
        )

        candidates.remove(removed)

        records.append({
            "target": target,
            "model_id": removed,
            "status": "excluded_common_support",
        })

    scores = {}

    for model_id in candidates:

        daily_errors = []

        for fold_id, payload in predictions_by_fold.items():

            validation, eligible, predictions = payload

            common = common_sets[fold_id]

            residual = predictions[model_id].loc[
                common,
                "absolute_residual_c",
            ]

            daily = residual.groupby(
                validation.loc[common, "date"]
            ).mean()

            daily_errors.extend(daily.tolist())

            records.append({
                "target": target,
                "fold": fold_id,
                "model_id": model_id,
                "status": "common_support_scored",
                "common_rows": int(common.sum()),
                "common_coverage": float(
                    common.sum() / eligible.sum()
                ),
                "date_macro_mae_c": float(daily.mean()),
                "scored_dates": int(len(daily)),
            })

        scores[model_id] = float(
            np.mean(daily_errors)
        )

    selected = "TH0"

    for candidate in MODEL_IDS[1:]:

        if candidate not in scores:
            continue

        baseline = scores[selected]

        if baseline <= 0:
            continue

        gain = (
            baseline - scores[candidate]
        ) / baseline

        if gain >= improvement_required:
            selected = candidate

    summary = {
        "target": target,
        "selected_model": selected,
        "candidate_scores": scores,
        "excluded_models": [
            model_id for model_id in MODEL_IDS
            if model_id not in candidates
        ],
        "selection_scope": "training_only",
        "selection_metric": "date_macro_mae_c",
        "equal_scored_date_weighting": True,
        "primary_horizon_seconds": int(
            config["temporal"]["primary_horizon_seconds"]
        ),
        "required_relative_improvement":
            improvement_required,
    }

    return selected, pd.DataFrame(records), summary


# ============================================================
# 11. RESIDUAL CALIBRATION
# ============================================================

def calibrate_thermal_residuals(
    pairs,
    predictions,
    config,
):

    require_partition(pairs, "calibration")

    if not predictions.index.equals(pairs.index):
        raise ValueError("Misaligned calibration predictions.")

    values = predictions[
        "residual_c"
    ].dropna().to_numpy(dtype=float)

    minimum = int(
        config["calibration"]["minimum_observations"]
    )

    result = {
        "observations": int(len(values)),
        "center_c": None,
        "scale_c": None,
        "method": None,
        "status": "insufficient_observations",
    }

    if len(values) < minimum:
        return result

    center = float(np.median(values))

    mad = float(
        np.median(np.abs(values - center))
    )

    scale = 1.4826 * mad

    method = "mad"

    if scale <= 0 and config[
        "calibration"
    ].get("allow_iqr_fallback", True):

        q25, q75 = np.quantile(
            values,
            [0.25, 0.75],
        )

        scale = float(
            (q75 - q25) / 1.349
        )

        method = "iqr"

    result["center_c"] = center

    if not np.isfinite(scale) or scale <= 0:

        result["status"] = "zero_scale"
        result["method"] = "zero_scale"

        return result

    z = (values - center) / scale

    result.update({
        "scale_c": float(scale),
        "method": method,
        "status": "calibrated",
        "absolute_z_q95": float(
            np.quantile(np.abs(z), 0.95)
        ),
        "absolute_z_q99": float(
            np.quantile(np.abs(z), 0.99)
        ),
        "positive_z_q95": float(
            np.quantile(z, 0.95)
        ),
        "positive_z_q99": float(
            np.quantile(z, 0.99)
        ),
    })

    return result


def apply_thermal_calibration(
    predictions,
    calibration,
):

    result = predictions.copy()

    result["standardized_residual"] = np.nan

    if calibration["status"] == "calibrated":

        result["standardized_residual"] = (
            result["residual_c"]
            - calibration["center_c"]
        ) / calibration["scale_c"]

    result["absolute_standardized_residual"] = (
        result["standardized_residual"].abs()
    )

    result["standardized_residual_available_flag"] = (
        result["standardized_residual"].notna()
    )

    return result


# ============================================================
# 12. EVALUATION
# ============================================================

def evaluate_thermal_reference(
    pairs,
    predictions,
):

    metrics = regression_metrics(
        pairs["future_temperature"],
        predictions["expected_temperature_c"],
    )

    eligible = int(
        predictions["input_eligible_flag"].sum()
    )

    extrapolated = int(
        predictions["extrapolation_flag"]
        .fillna(False).sum()
    )

    metrics.update({
        "total_rows": int(len(pairs)),
        "eligible_rows": eligible,
        "target_available_rows": int(
            pairs["target_available_flag"].sum()
        ),
        "prediction_rows": int(
            predictions["prediction_available_flag"].sum()
        ),
        "extrapolation_rows": extrapolated,
        "invalid_prediction_rows": int(
            predictions["invalid_prediction_flag"].sum()
        ),
        "residual_coverage_pct": (
            100.0 * metrics["scored_rows"] / len(pairs)
            if len(pairs)
            else np.nan
        ),
        "standardized_residual_rows": int(
            predictions.get(
                "standardized_residual_available_flag",
                pd.Series(False, index=pairs.index),
            ).sum()
        ),
    })

    return metrics


def compare_with_persistence(
    pairs,
    predictions,
):

    common = (
        predictions["residual_available_flag"]
        & pairs["origin_temperature"].notna()
        & pairs["future_temperature"].notna()
    )

    actual = pairs.loc[
        common,
        "future_temperature",
    ]

    persistence = pairs.loc[
        common,
        "origin_temperature",
    ]

    model_prediction = predictions.loc[
        common,
        "expected_temperature_c",
    ]

    baseline = regression_metrics(
        actual,
        persistence,
    )

    candidate = regression_metrics(
        actual,
        model_prediction,
    )

    denominator = baseline["mae_c"]

    improvement = (
        100.0 * (
            denominator - candidate["mae_c"]
        ) / denominator
        if np.isfinite(denominator)
        and denominator > 0
        else np.nan
    )

    return {
        "common_rows": int(common.sum()),
        "persistence_mae_c": baseline["mae_c"],
        "model_mae_c": candidate["mae_c"],
        "persistence_rmse_c": baseline["rmse_c"],
        "model_rmse_c": candidate["rmse_c"],
        "relative_mae_improvement_pct":
            float(improvement),
    }


# ============================================================
# 13. PREDICTION INTEGRITY
# ============================================================

def verify_thermal_predictions(
    pairs,
    predictions,
):

    if not pairs.index.equals(predictions.index):
        raise RuntimeError("Prediction index mismatch.")

    expected_residual = (
        pairs["future_temperature"]
        - predictions["expected_temperature_c"]
    )

    scored = predictions["residual_available_flag"]

    consistency_errors = int(
        (
            ~np.isclose(
                expected_residual.loc[scored],
                predictions.loc[scored, "residual_c"],
                rtol=1e-10,
                atol=1e-10,
            )
        ).sum()
    )

    unsupported = (
        predictions["extrapolation_flag"]
        .fillna(False)
        & predictions["prediction_available_flag"]
    )

    target_errors = (
        scored
        & ~pairs["target_available_flag"]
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
            len(pairs) == len(predictions),
        "index_preserved": True,
        "residual_consistency_errors":
            consistency_errors,
        "unsupported_predictions":
            int(unsupported.sum()),
        "residuals_without_target":
            int(target_errors.sum()),
        "infinite_values":
            infinite_values,
    }

    result["passed"] = bool(
        result["row_count_preserved"]
        and consistency_errors == 0
        and not unsupported.any()
        and not target_errors.any()
        and infinite_values == 0
    )

    if not result["passed"]:
        raise RuntimeError(
            f"Thermal prediction integrity failed: {result}"
        )

    return result