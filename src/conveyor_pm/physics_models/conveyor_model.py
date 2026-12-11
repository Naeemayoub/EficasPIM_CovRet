
"""
Physics-informed conveyor transmission reference models.

PIM_CovRet

Models
------
C1  : Proportional transmission reference.
C2  : Affine transmission reference.
C2M : Affine reference fitted on tension-matched support.
C3  : Tension-conditioned affine reference.

Important
---------
The identified relationships represent empirical operational
references, not independently calibrated gearbox parameters.

Relative transmission deficit is not verified physical slip.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from scipy.optimize import least_squares


# ============================================================
# 1. Configuration
# ============================================================

DEFAULT_COLUMNS = {
    "timestamp": "timestamp",
    "segment": "segment_id",
    "date": "acquisition_date",
    "partition": "reference_partition",
    "motor_speed": "motor_speed_rpm_valid",
    "encoder_speed": "encoder_rpm_valid",
    "tension": "belt_tension_n_valid",
}


MODEL_PARAMETERS = {
    "C1": ("motor_coefficient",),

    "C2": (
        "intercept",
        "motor_coefficient",
    ),

    "C2M": (
        "intercept",
        "motor_coefficient",
    ),

    "C3": (
        "intercept",
        "motor_coefficient",
        "tension_coefficient",
    ),
}


PARTITIONS = (
    "train",
    "calibration",
    "evaluation",
)


# ============================================================
# 2. Numerical utilities
# ============================================================

def finite_numeric(values):

    result = pd.to_numeric(
        values,
        errors="coerce",
    ).astype(float)

    return result.where(
        np.isfinite(result)
    )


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
        "center": None,
        "scale": None,
        "method": None,
        "status": "insufficient_observations",
    }

    if len(values) < minimum_observations:
        return result

    center = float(np.median(values))

    mad = float(
        np.median(
            np.abs(values - center)
        )
    )

    scale = 1.4826 * mad

    method = "mad"

    if scale <= 0 and allow_iqr_fallback:

        q25, q75 = np.quantile(
            values,
            [0.25, 0.75],
        )

        scale = float(
            (q75 - q25) / 1.349
        )

        method = "iqr"

    result["center"] = center

    if not np.isfinite(scale) or scale <= 0:

        result["status"] = "zero_scale"

        return result

    result.update({
        "scale": float(scale),
        "method": method,
        "status": "calibrated",
    })

    return result


# ============================================================
# 3. Prepare causal reference dataset
# ============================================================

def prepare_conveyor_reference_data(
    raw,
    config,
):

    columns = {
        **DEFAULT_COLUMNS,
        **config.get("columns", {}),
    }

    missing = [
        name
        for name in columns.values()
        if name not in raw.columns
    ]

    if missing:
        raise KeyError(
            f"Missing required columns: {missing}"
        )

    for key in (
        "motor_speed",
        "encoder_speed",
        "tension",
    ):

        if not columns[key].endswith("_valid"):

            raise ValueError(
                "Measured-only sensor inputs required."
            )

    result = pd.DataFrame({

        "timestamp": pd.to_datetime(
            raw[columns["timestamp"]],
            utc=True,
            errors="raise",
        ),

        "segment": raw[
            columns["segment"]
        ].astype("string"),

        "date": pd.to_datetime(
            raw[columns["date"]],
            errors="raise",
        ).dt.strftime("%Y-%m-%d"),

        "partition": raw[
            columns["partition"]
        ].astype("string"),

        "motor_speed": finite_numeric(
            raw[columns["motor_speed"]]
        ),

        "encoder_speed": finite_numeric(
            raw[columns["encoder_speed"]]
        ),

        "tension": finite_numeric(
            raw[columns["tension"]]
        ),
    })

    keys = [
        "timestamp",
        "segment",
        "date",
        "partition",
    ]

    if result[keys].isna().any().any():

        raise ValueError(
            "Missing temporal identifiers."
        )

    if result.duplicated(
        ["segment", "timestamp"]
    ).any():

        raise ValueError(
            "Duplicate temporal keys."
        )

    if not set(
        result["partition"].unique()
    ).issubset(PARTITIONS):

        raise ValueError(
            "Invalid partition assignments."
        )

    if not result["date"].eq(
        result["timestamp"].dt.strftime(
            "%Y-%m-%d"
        )
    ).all():

        raise ValueError(
            "Acquisition date differs from UTC date."
        )

    result = (
        result.sort_values(
            ["segment", "timestamp"],
            kind="stable",
        )
        .reset_index(drop=True)
    )

    operating = config.get(
        "operating_conditions",
        {},
    )

    sampling = float(
        operating.get(
            "sampling_interval_seconds",
            1.0,
        )
    )

    minimum_motor = float(
        operating.get(
            "minimum_motor_speed_rpm",
            5.0,
        )
    )

    minimum_encoder = float(
        operating.get(
            "minimum_fitting_encoder_speed_rpm",
            5.0,
        )
    )

    maximum_gradient = float(
        operating.get(
            "maximum_motor_gradient_rpm_s",
            10.0,
        )
    )

    if (
        sampling <= 0
        or minimum_motor < 0
        or minimum_encoder < 0
        or maximum_gradient <= 0
    ):

        raise ValueError(
            "Invalid operating configuration."
        )

    grouped = result.groupby(
        "segment",
        sort=False,
    )

    previous_motor = grouped[
        "motor_speed"
    ].shift(1)

    previous_timestamp = grouped[
        "timestamp"
    ].shift(1)

    elapsed = (
        result["timestamp"]
        - previous_timestamp
    ).dt.total_seconds()

    consecutive = elapsed.eq(sampling)

    gradient = (
        result["motor_speed"]
        - previous_motor
    ) / sampling

    result["motor_gradient_rpm_s"] = (
        gradient.where(consecutive)
    )

    result["motor_available"] = (
        result["motor_speed"].notna()
    )

    result["encoder_available"] = (
        result["encoder_speed"].notna()
    )

    result["tension_available"] = (
        result["tension"].notna()
        & result["tension"].gt(0)
    )

    result["forward_operation"] = (
        result["motor_speed"].gt(
            minimum_motor
        )
    )

    result["steady_operation"] = (

        consecutive

        & previous_motor.gt(
            minimum_motor
        )

        & result[
            "motor_gradient_rpm_s"
        ].abs().lt(
            maximum_gradient
        )
    )

    # Independent of the encoder target.
    result["monitoring_eligible"] = (

        result["motor_available"]

        & result["forward_operation"]

        & result["steady_operation"]
    )

    # Positive encoder speed is required only
    # when identifying the operational reference.
    result["fitting_eligible"] = (

        result["monitoring_eligible"]

        & result["encoder_available"]

        & result["encoder_speed"].gt(
            minimum_encoder
        )
    )

    result["matched_fitting_eligible"] = (

        result["fitting_eligible"]

        & result["tension_available"]
    )

    result["encoder_standstill_flag"] = (

        result["monitoring_eligible"]

        & result["encoder_available"]

        & result["encoder_speed"].abs().le(
            minimum_encoder
        )
    )

    return result


# ============================================================
# 4. Design matrices
# ============================================================

def build_design_matrix(
    data,
    model_id,
):

    if model_id not in MODEL_PARAMETERS:

        raise ValueError(
            f"Unknown model: {model_id}"
        )

    motor = data[
        "motor_speed"
    ].to_numpy(dtype=float)

    ones = np.ones(
        len(data),
        dtype=float,
    )

    if model_id == "C1":

        return motor.reshape(-1, 1)

    if model_id in ("C2", "C2M"):

        return np.column_stack([
            ones,
            motor,
        ])

    tension = data[
        "tension"
    ].to_numpy(dtype=float)

    return np.column_stack([
        ones,
        motor,
        tension,
    ])


def model_input_columns(model_id):

    if model_id == "C3":

        return [
            "motor_speed",
            "tension",
        ]

    return ["motor_speed"]


# ============================================================
# 5. Regression metrics
# ============================================================

def regression_metrics(
    observed,
    predicted,
):

    observed = np.asarray(
        observed,
        dtype=float,
    )

    predicted = np.asarray(
        predicted,
        dtype=float,
    )

    valid = (
        np.isfinite(observed)
        & np.isfinite(predicted)
    )

    y = observed[valid]
    p = predicted[valid]

    if len(y) == 0:

        return {
            "scored_rows": 0,
            "mae": None,
            "rmse": None,
            "median_absolute_error": None,
            "bias": None,
            "r2": None,
        }

    residual = y - p

    sse = np.sum(residual ** 2)

    sst = np.sum(
        (y - np.mean(y)) ** 2
    )

    r2 = (
        float(1 - sse / sst)
        if sst > 0
        else None
    )

    return {
        "scored_rows": int(len(y)),

        "mae": float(
            np.mean(
                np.abs(residual)
            )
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


# ============================================================
# 6. Frozen reference model
# ============================================================

@dataclass(frozen=True)
class ConveyorReferenceModel:

    model_id: str

    parameter_names: tuple

    coefficients: tuple

    training_rows: int

    training_dates: tuple

    input_support: dict

    matrix_rank: int

    condition_number: float

    optimization_scale: float | None

    optimization_scale_method: str

    function_evaluations: int

    converged: bool

    active_bounds: tuple

    training_metrics: dict

    def to_dict(self):

        return asdict(self)

    @classmethod
    def from_dict(cls, payload):

        payload = dict(payload)

        for key in (
            "parameter_names",
            "coefficients",
            "training_dates",
            "active_bounds",
        ):

            payload[key] = tuple(
                payload[key]
            )

        return cls(**payload)


# ============================================================
# 7. Constrained robust estimation
# ============================================================

def fit_conveyor_reference(
    data,
    model_id,
    config,
):

    if model_id not in MODEL_PARAMETERS:

        raise ValueError(
            f"Unknown model: {model_id}"
        )

    if data.empty:

        raise ValueError(
            "Empty training dataset."
        )

    if not data["partition"].eq(
        "train"
    ).all():

        raise ValueError(
            "Reference fitting requires training rows only."
        )

    fitting = config.get(
        "fitting",
        {},
    )

    minimum_observations = int(
        fitting.get(
            "minimum_training_observations",
            100,
        )
    )

    delta = float(
        fitting.get(
            "huber_delta",
            1.345,
        )
    )

    maximum_evaluations = int(
        fitting.get(
            "maximum_function_evaluations",
            5000,
        )
    )

    maximum_condition = float(
        fitting.get(
            "maximum_condition_number",
            1000000.0,
        )
    )

    minimum_coefficient = float(
        fitting.get(
            "minimum_transmission_coefficient",
            0.000001,
        )
    )

    if (
        minimum_observations < 2
        or delta <= 0
        or maximum_evaluations < 1
        or maximum_condition <= 1
        or minimum_coefficient <= 0
    ):

        raise ValueError(
            "Invalid fitting configuration."
        )

    eligibility_column = (

        "matched_fitting_eligible"

        if model_id in ("C2M", "C3")

        else "fitting_eligible"
    )

    eligible = data.loc[
        data[eligibility_column]
    ].copy()

    X = build_design_matrix(
        eligible,
        model_id,
    )

    y = eligible[
        "encoder_speed"
    ].to_numpy(dtype=float)

    finite = (

        np.isfinite(X).all(axis=1)

        & np.isfinite(y)
    )

    X = X[finite]
    y = y[finite]

    eligible = eligible.loc[finite]

    if len(y) < minimum_observations:

        raise ValueError(
            f"{model_id}: insufficient training observations."
        )

    # Scale columns to improve numerical conditioning.
    # No centering is used, preserving the original
    # physical coefficient constraints.
    column_scale = np.sqrt(
        np.mean(X ** 2, axis=0)
    )

    if np.any(
        ~np.isfinite(column_scale)
        | (column_scale <= 0)
    ):

        raise ValueError(
            "Degenerate design matrix."
        )

    X_scaled = X / column_scale

    rank = int(
        np.linalg.matrix_rank(X_scaled)
    )

    condition_number = float(
        np.linalg.cond(X_scaled)
    )

    if rank != X.shape[1]:

        raise ValueError(
            f"{model_id}: rank-deficient design matrix."
        )

    if (
        not np.isfinite(condition_number)
        or condition_number > maximum_condition
    ):

        raise ValueError(
            f"{model_id}: poorly conditioned design matrix."
        )

    initial, *_ = np.linalg.lstsq(
        X_scaled,
        y,
        rcond=None,
    )

    parameter_names = MODEL_PARAMETERS[
        model_id
    ]

    motor_index = parameter_names.index(
        "motor_coefficient"
    )

    lower = np.full(
        X.shape[1],
        -np.inf,
    )

    upper = np.full(
        X.shape[1],
        np.inf,
    )

    lower[motor_index] = (

        minimum_coefficient

        * column_scale[motor_index]
    )

    initial[motor_index] = max(

        initial[motor_index],

        lower[motor_index] * 1.01,
    )

    initial_residual = (
        y - X_scaled @ initial
    )

    scale_report = robust_location_scale(

        initial_residual,

        minimum_observations=2,

        allow_iqr_fallback=True,
    )

    optimization_scale = scale_report[
        "scale"
    ]

    if optimization_scale is None:

        # A numerically exact feasible solution
        # does not require an arbitrary scale floor.
        numerical_tolerance = (

            100

            * np.finfo(float).eps

            * max(
                1.0,
                float(np.max(np.abs(y))),
            )
        )

        if np.max(
            np.abs(initial_residual)
        ) > numerical_tolerance:

            raise ValueError(
                f"{model_id}: robust optimization "
                "scale is unavailable."
            )

        fitted_scaled = initial

        converged = True

        evaluations = 0

        scale_method = "exact_solution"

        active_bounds = tuple(
            0 for _ in initial
        )

    else:

        def residual_function(parameters):

            return (
                X_scaled @ parameters - y
            ) / optimization_scale

        def jacobian_function(parameters):

            return (
                X_scaled / optimization_scale
            )

        solution = least_squares(

            residual_function,

            x0=initial,

            jac=jacobian_function,

            bounds=(lower, upper),

            loss="huber",

            f_scale=delta,

            max_nfev=maximum_evaluations,

            x_scale="jac",
        )

        if not solution.success:

            raise RuntimeError(
                f"{model_id}: optimization failed: "
                f"{solution.message}"
            )

        fitted_scaled = solution.x

        converged = bool(
            solution.success
        )

        evaluations = int(
            solution.nfev
        )

        scale_method = scale_report[
            "method"
        ]

        active_bounds = tuple(
            int(v)
            for v in solution.active_mask
        )

    coefficients = (
        fitted_scaled / column_scale
    )

    if not np.isfinite(
        coefficients
    ).all():

        raise RuntimeError(
            "Nonfinite fitted coefficients."
        )

    if coefficients[motor_index] <= 0:

        raise RuntimeError(
            "Nonpositive transmission coefficient."
        )

    predictions = X @ coefficients

    if np.any(predictions < 0):

        raise ValueError(
            f"{model_id}: negative expected "
            "encoder speeds on fitting support."
        )

    support = {}

    for name in model_input_columns(
        model_id
    ):

        support[name] = {

            "minimum": float(
                eligible[name].min()
            ),

            "maximum": float(
                eligible[name].max()
            ),
        }

    return ConveyorReferenceModel(

        model_id=model_id,

        parameter_names=parameter_names,

        coefficients=tuple(
            float(v)
            for v in coefficients
        ),

        training_rows=int(len(y)),

        training_dates=tuple(
            sorted(
                eligible["date"].unique()
            )
        ),

        input_support=support,

        matrix_rank=rank,

        condition_number=condition_number,

        optimization_scale=optimization_scale,

        optimization_scale_method=scale_method,

        function_evaluations=evaluations,

        converged=converged,

        active_bounds=active_bounds,

        training_metrics=regression_metrics(
            y,
            predictions,
        ),
    )


# ============================================================
# 8. Prediction and residual generation
# ============================================================

def predict_conveyor_reference(
    model,
    data,
    config,
):

    X = build_design_matrix(
        data,
        model.model_id,
    )

    coefficients = np.asarray(
        model.coefficients,
        dtype=float,
    )

    input_eligible = (

        data["monitoring_eligible"]

        .to_numpy(dtype=bool)

        & np.isfinite(X).all(axis=1)
    )

    if model.model_id == "C3":

        input_eligible &= data[
            "tension_available"
        ].to_numpy(dtype=bool)

    outside = np.zeros(
        len(data),
        dtype=bool,
    )

    for name, bounds in (
        model.input_support.items()
    ):

        values = data[
            name
        ].to_numpy(dtype=float)

        outside |= (

            (values < bounds["minimum"])

            | (values > bounds["maximum"])
        )

    extrapolation = (
        input_eligible & outside
    )

    abstain = config.get(
        "support",
        {},
    ).get(
        "abstain_on_extrapolation",
        True,
    )

    prediction_eligible = (
        input_eligible.copy()
    )

    if abstain:

        prediction_eligible &= ~outside

    raw_expected = X @ coefficients

    invalid_prediction = (

        prediction_eligible

        & (
            ~np.isfinite(raw_expected)

            | (raw_expected < 0)
        )
    )

    prediction_eligible &= (
        ~invalid_prediction
    )

    expected = np.full(
        len(data),
        np.nan,
    )

    expected[prediction_eligible] = (
        raw_expected[prediction_eligible]
    )

    observed = data[
        "encoder_speed"
    ].to_numpy(dtype=float)

    target_available = (
        np.isfinite(observed)
    )

    residual_available = (

        prediction_eligible

        & target_available
    )

    residual = np.full(
        len(data),
        np.nan,
    )

    residual[residual_available] = (

        observed[residual_available]

        - expected[residual_available]
    )

    minimum_expected = float(

        config.get(
            "operating_conditions",
            {},
        ).get(
            "minimum_expected_encoder_speed_rpm",
            5.0,
        )
    )

    relative_available = (

        residual_available

        & (expected >= minimum_expected)

        & (expected > 0)
    )

    relative_deficit = np.full(
        len(data),
        np.nan,
    )

    relative_deficit[relative_available] = (

        -residual[relative_available]

        / expected[relative_available]
    )

    result = pd.DataFrame({

        "expected_encoder_rpm": expected,

        "residual_rpm": residual,

        "absolute_residual_rpm": np.abs(
            residual
        ),

        "relative_deficit": relative_deficit,

        "input_eligible_flag": input_eligible,

        "target_available_flag": target_available,

        "prediction_available_flag": (
            prediction_eligible
        ),

        "residual_available_flag": (
            residual_available
        ),

        "relative_deficit_available_flag": (
            relative_available
        ),

        "extrapolation_flag": pd.array(

            np.where(
                input_eligible,
                extrapolation,
                None,
            ),

            dtype="boolean",
        ),

        "invalid_prediction_flag": (
            invalid_prediction
        ),

    }, index=data.index)

    return result


# ============================================================
# 9. Chronological training validation
# ============================================================

def create_expanding_folds(
    train,
    config,
):

    if not train["partition"].eq(
        "train"
    ).all():

        raise ValueError(
            "Validation folds require training data only."
        )

    settings = config.get(
        "model_selection",
        {},
    )

    minimum_dates = int(
        settings.get(
            "minimum_training_dates",
            5,
        )
    )

    number_folds = int(
        settings.get(
            "expanding_window_folds",
            3,
        )
    )

    dates = sorted(
        train["date"].unique()
    )

    if number_folds < 1:

        raise ValueError(
            "At least one validation fold required."
        )

    if len(dates) < (
        minimum_dates + number_folds
    ):

        raise ValueError(
            "Insufficient training dates for validation."
        )

    validation_dates = np.array_split(

        np.asarray(
            dates[minimum_dates:],
            dtype=object,
        ),

        number_folds,
    )

    folds = []

    for fold_id, validation in enumerate(
        validation_dates,
        start=1,
    ):

        validation = list(validation)

        fitting_dates = [
            date
            for date in dates
            if date < validation[0]
        ]

        fitting_data = train.loc[
            train["date"].isin(
                fitting_dates
            )
        ]

        validation_data = train.loc[
            train["date"].isin(
                validation
            )
        ]

        if set(
            fitting_data["segment"]
        ).intersection(
            validation_data["segment"]
        ):

            raise ValueError(
                "Segment leakage across validation folds."
            )

        if (
            fitting_data["timestamp"].max()

            >= validation_data["timestamp"].min()
        ):

            raise ValueError(
                "Nonchronological validation fold."
            )

        folds.append((

            fold_id,

            fitting_data,

            validation_data,
        ))

    return folds


def date_macro_mae(
    data,
    predictions,
):

    absolute_error = predictions[
        "absolute_residual_rpm"
    ]

    daily = absolute_error.groupby(
        data["date"]
    ).mean().dropna()

    if daily.empty:
        return None

    return float(daily.mean())


def select_primary_model(
    train,
    config,
):

    folds = create_expanding_folds(
        train,
        config,
    )

    settings = config.get(
        "model_selection",
        {},
    )

    minimum_observations = int(
        settings.get(
            "minimum_validation_observations",
            100,
        )
    )

    minimum_coverage = float(
        settings.get(
            "minimum_validation_coverage",
            0.80,
        )
    )

    improvement_required = float(
        settings.get(
            "relative_improvement_required",
            0.01,
        )
    )

    records = []

    for fold_id, fitting, validation in folds:

        models = {}

        predictions = {}

        errors = {}

        eligible = validation[
            "fitting_eligible"
        ]

        eligible_count = int(
            eligible.sum()
        )

        for model_id in ("C1", "C2"):

            try:

                models[model_id] = (
                    fit_conveyor_reference(
                        fitting,
                        model_id,
                        config,
                    )
                )

                predictions[model_id] = (
                    predict_conveyor_reference(
                        models[model_id],
                        validation,
                        config,
                    )
                )

            except (
                ValueError,
                RuntimeError,
            ) as error:

                errors[model_id] = str(error)

        # Compare equations on common validation
        # observations rather than different support.
        common = eligible.copy()

        if len(predictions) == 2:

            for prediction in (
                predictions.values()
            ):

                common &= prediction[
                    "residual_available_flag"
                ]

        else:

            common[:] = False

        common_count = int(
            common.sum()
        )

        coverage = (

            common_count / eligible_count

            if eligible_count
            else 0.0
        )

        valid_fold = (

            len(predictions) == 2

            and common_count >= minimum_observations

            and coverage >= minimum_coverage
        )

        for model_id in ("C1", "C2"):

            macro_mae = None

            if valid_fold:

                macro_mae = date_macro_mae(

                    validation.loc[common],

                    predictions[
                        model_id
                    ].loc[common],
                )

            records.append({

                "model_id": model_id,

                "fold": fold_id,

                "training_dates": int(
                    fitting["date"].nunique()
                ),

                "validation_dates": int(
                    validation["date"].nunique()
                ),

                "validation_start": (
                    validation["date"].min()
                ),

                "validation_end": (
                    validation["date"].max()
                ),

                "eligible_rows": eligible_count,

                "common_scored_rows": common_count,

                "coverage": coverage,

                "date_macro_mae": macro_mae,

                "valid_fold": bool(valid_fold),

                "error": errors.get(
                    model_id
                ),
            })

    report = pd.DataFrame(records)

    if not report["valid_fold"].all():

        raise RuntimeError(
            "Primary model selection failed: "
            "one or more validation folds did not "
            "satisfy the predefined common-support "
            "requirements."
        )

    scores = report.groupby(
        "model_id"
    )["date_macro_mae"].mean()

    c1_score = float(scores["C1"])

    c2_score = float(scores["C2"])

    improvement = (

        1 - c2_score / c1_score

        if c1_score > 0

        else 0.0
    )

    selected = (

        "C2"

        if improvement >= improvement_required

        else "C1"
    )

    report["selected"] = report[
        "model_id"
    ].eq(selected)

    summary = {

        "selected_model": selected,

        "C1_validation_mae": c1_score,

        "C2_validation_mae": c2_score,

        "relative_improvement": float(
            improvement
        ),

        "required_improvement": (
            improvement_required
        ),

        "selection_scope": "training_only",

        "common_validation_support": True,
    }

    return selected, report, summary


# ============================================================
# 10. Calibration-only residual normalization
# ============================================================

def calibrate_conveyor_residuals(
    data,
    predictions,
    config,
):

    if not data["partition"].eq(
        "calibration"
    ).all():

        raise ValueError(
            "Residual calibration requires "
            "calibration observations only."
        )

    settings = config.get(
        "calibration",
        {},
    )

    calibration = robust_location_scale(

        predictions[
            "residual_rpm"
        ].to_numpy(dtype=float),

        minimum_observations=int(
            settings.get(
                "minimum_observations",
                100,
            )
        ),

        allow_iqr_fallback=bool(
            settings.get(
                "allow_iqr_fallback",
                True,
            )
        ),
    )

    calibration["fit_partition"] = (
        "calibration"
    )

    if calibration["status"] == "calibrated":

        z = (

            predictions["residual_rpm"]

            - calibration["center"]

        ) / calibration["scale"]

        z = z.dropna().abs()

        for quantile, label in (

            (0.95, "absolute_z_q95"),

            (0.99, "absolute_z_q99"),

            (0.999, "absolute_z_q999"),
        ):

            calibration[label] = float(
                z.quantile(quantile)
            )

    return calibration


def apply_residual_calibration(
    predictions,
    calibration,
):

    result = predictions.copy()

    if calibration["status"] != "calibrated":

        result["standardized_residual"] = (
            np.nan
        )

    else:

        result["standardized_residual"] = (

            result["residual_rpm"]

            - calibration["center"]

        ) / calibration["scale"]

    result["absolute_standardized_residual"] = (

        result[
            "standardized_residual"
        ].abs()
    )

    result["standardized_residual_available_flag"] = (

        result[
            "standardized_residual"
        ].notna()
    )

    return result


# ============================================================
# 11. Common-support ablation
# ============================================================

def compare_reference_models(
    data,
    predictions_a,
    predictions_b,
    model_a,
    model_b,
):

    common = (

        predictions_a[
            "residual_available_flag"
        ]

        & predictions_b[
            "residual_available_flag"
        ]
    )

    observed = data.loc[
        common,
        "encoder_speed",
    ]

    metrics_a = regression_metrics(

        observed,

        predictions_a.loc[
            common,
            "expected_encoder_rpm",
        ],
    )

    metrics_b = regression_metrics(

        observed,

        predictions_b.loc[
            common,
            "expected_encoder_rpm",
        ],
    )

    mae_a = metrics_a["mae"]

    mae_b = metrics_b["mae"]

    improvement = None

    if (
        mae_a is not None
        and mae_b is not None
        and mae_a > 0
    ):

        improvement = float(

            100 * (
                1 - mae_b / mae_a
            )
        )

    return {

        "model_a": model_a,

        "model_b": model_b,

        "common_rows": int(
            common.sum()
        ),

        "common_dates": int(

            data.loc[
                common,
                "date",
            ].nunique()
        ),

        "mae_a": mae_a,

        "mae_b": mae_b,

        "rmse_a": metrics_a["rmse"],

        "rmse_b": metrics_b["rmse"],

        "r2_a": metrics_a["r2"],

        "r2_b": metrics_b["r2"],

        "relative_mae_improvement_pct": (
            improvement
        ),
    }