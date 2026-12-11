
"""
Physics-informed belt tension references.

PIM_CovRet

T1  : Constant median reference.
T2  : Speed-conditioned reference.
T3  : Speed and current reference.
T4  : Nonlinear operating-context reference.
T4M : T4 fitted on vision-matched training support.
T5  : Vision-conditioned reference.

The measured tension regimes are descriptive categories,
not verified healthy or failed states.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from scipy.optimize import least_squares

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    log_loss,
)

from .conveyor_model import (
    robust_location_scale,
    regression_metrics,
    create_expanding_folds,
)


# ============================================================
# 1. Constants and model definitions
# ============================================================

PARTITIONS = (
    "train",
    "calibration",
    "evaluation",
)

REGIME_NAMES = {
    0: "near_zero",
    1: "intermediate",
    2: "elevated",
}

DEFAULT_COLUMNS = {
    "timestamp": "timestamp",
    "availability_timestamp": "data_available_timestamp",
    "segment": "segment_id",
    "date": "acquisition_date",
    "partition": "reference_partition",
    "motor_speed": "motor_speed_rpm_valid",
    "motor_current": "motor_current_a_valid",
    "tension": "belt_tension_n_valid",
    "vision_count": "vis_feat_detection_count",
    "vision_available": "vis_feat_observation_available_flag",
}

MODEL_TERMS = {
    "T1": (
        "intercept",
    ),

    "T2": (
        "intercept",
        "speed_scaled",
    ),

    "T3": (
        "intercept",
        "speed_scaled",
        "motor_current",
    ),

    "T4": (
        "intercept",
        "speed_scaled",
        "speed_squared",
        "motor_current",
        "gradient_scaled",
    ),

    "T4M": (
        "intercept",
        "speed_scaled",
        "speed_squared",
        "motor_current",
        "gradient_scaled",
    ),

    "T5": (
        "intercept",
        "speed_scaled",
        "speed_squared",
        "motor_current",
        "gradient_scaled",
        "vision_count",
    ),
}

PRIMARY_MODELS = (
    "T1",
    "T2",
    "T3",
    "T4",
)

CLASSIFIER_INPUTS = (
    "speed_scaled",
    "motor_current",
    "gradient_scaled",
)


# ============================================================
# 2. Numerical and partition utilities
# ============================================================

def finite_numeric(values):

    result = pd.to_numeric(
        values,
        errors="coerce",
    ).astype(float)

    return result.where(
        np.isfinite(result)
    )


def require_partition(data, partition):

    if data.empty:

        raise ValueError(
            f"Empty {partition} partition."
        )

    if not data["partition"].eq(
        partition
    ).all():

        raise ValueError(
            f"Operation requires {partition} rows only."
        )


def validate_partition_integrity(data):

    if not set(
        data["partition"].unique()
    ).issubset(PARTITIONS):

        raise ValueError(
            "Invalid partition assignment."
        )

    for column in ("date", "segment"):

        counts = data.groupby(
            column
        )["partition"].nunique()

        if counts.gt(1).any():

            raise ValueError(
                f"Partition overlap in {column}."
            )

    present = [
        p for p in PARTITIONS
        if data["partition"].eq(p).any()
    ]

    for earlier, later in zip(
        present[:-1],
        present[1:],
    ):

        maximum = data.loc[
            data["partition"].eq(earlier),
            "timestamp",
        ].max()

        minimum = data.loc[
            data["partition"].eq(later),
            "timestamp",
        ].min()

        if maximum >= minimum:

            raise ValueError(
                "Nonchronological partitions."
            )


# ============================================================
# 3. Descriptive tension regime classification
# ============================================================

def classify_tension_regimes(
    tension,
    config,
):

    settings = config.get(
        "tension_regimes",
        {},
    )

    low = float(
        settings.get(
            "near_zero_threshold_n",
            0.1,
        )
    )

    high = float(
        settings.get(
            "elevated_threshold_n",
            1.5,
        )
    )

    if not 0 < low < high:

        raise ValueError(
            "Invalid tension regime thresholds."
        )

    values = finite_numeric(tension)

    result = pd.Series(
        pd.NA,
        index=values.index,
        dtype="Int64",
    )

    result.loc[
        values.gt(0)
        & values.lt(low)
    ] = 0

    result.loc[
        values.ge(low)
        & values.lt(high)
    ] = 1

    result.loc[
        values.ge(high)
    ] = 2

    return result


# ============================================================
# 4. Prepare causal operating context
# ============================================================

def prepare_tension_reference_data(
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
        "motor_current",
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

        "data_available_timestamp": pd.to_datetime(
            raw[columns["availability_timestamp"]],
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

        "motor_current": finite_numeric(
            raw[columns["motor_current"]]
        ),

        "tension": finite_numeric(
            raw[columns["tension"]]
        ),

        "vision_count": finite_numeric(
            raw[columns["vision_count"]]
        ),

        "vision_available": raw[
            columns["vision_available"]
        ].astype("boolean").fillna(False),

    })

    temporal_columns = [
        "timestamp",
        "data_available_timestamp",
        "segment",
        "date",
        "partition",
    ]

    if result[
        temporal_columns
    ].isna().any().any():

        raise ValueError(
            "Missing temporal identifiers."
        )

    if result.duplicated(
        ["segment", "timestamp"]
    ).any():

        raise ValueError(
            "Duplicate temporal keys."
        )

    if not result["date"].eq(
        result["timestamp"].dt.strftime(
            "%Y-%m-%d"
        )
    ).all():

        raise ValueError(
            "UTC acquisition date mismatch."
        )

    validate_partition_integrity(result)

    settings = config.get(
        "operating_conditions",
        {},
    )

    sampling = float(
        settings.get(
            "sampling_interval_seconds",
            1.0,
        )
    )

    minimum_speed = float(
        settings.get(
            "minimum_motor_speed_rpm",
            5.0,
        )
    )

    maximum_gradient = float(
        settings.get(
            "maximum_speed_gradient_rpm_s",
            10.0,
        )
    )

    if (
        sampling <= 0
        or minimum_speed < 0
        or maximum_gradient <= 0
    ):

        raise ValueError(
            "Invalid operating conditions."
        )

    expected_availability = (
        result["timestamp"]
        + pd.to_timedelta(
            sampling,
            unit="s",
        )
    )

    if not result[
        "data_available_timestamp"
    ].eq(
        expected_availability
    ).all():

        raise ValueError(
            "Unexpected availability timestamps."
        )

    result = (
        result.sort_values(
            ["segment", "timestamp"],
            kind="stable",
        )
        .reset_index(drop=True)
    )

    # Preserve missing or invalid values.
    result["motor_current"] = result[
        "motor_current"
    ].where(
        result["motor_current"].ge(0)
    )

    result["tension"] = result[
        "tension"
    ].where(
        result["tension"].gt(0)
    )

    vision_valid = (
        result["vision_available"]

        & result["vision_count"].ge(0)

        & result["vision_count"].mod(1).eq(0)
    )

    result["vision_count"] = result[
        "vision_count"
    ].where(vision_valid)

    result["vision_available"] = (
        vision_valid.astype(bool)
    )

    grouped = result.groupby(
        "segment",
        sort=False,
    )

    previous_speed = grouped[
        "motor_speed"
    ].shift(1)

    previous_time = grouped[
        "timestamp"
    ].shift(1)

    elapsed = (
        result["timestamp"]
        - previous_time
    ).dt.total_seconds()

    consecutive = elapsed.eq(sampling)

    gradient = (
        result["motor_speed"]
        - previous_speed
    ) / sampling

    result["speed_gradient_rpm_s"] = (
        gradient.where(consecutive)
    )

    result["speed_scaled"] = (
        result["motor_speed"].abs()
        / 1000.0
    )

    result["speed_squared"] = (
        result["speed_scaled"] ** 2
    )

    result["gradient_scaled"] = (
        result[
            "speed_gradient_rpm_s"
        ].abs() / 100.0
    )

    forward = result[
        "motor_speed"
    ].gt(minimum_speed)

    steady = (
        consecutive

        & previous_speed.gt(
            minimum_speed
        )

        & result[
            "speed_gradient_rpm_s"
        ].abs().lt(
            maximum_gradient
        )
    )

    if not settings.get(
        "forward_operation_only",
        True,
    ):

        raise ValueError(
            "This reference version supports "
            "forward operation only."
        )

    if not settings.get(
        "steady_operation_only",
        True,
    ):

        raise ValueError(
            "This reference version supports "
            "steady operation only."
        )

    result["forward_operation"] = forward

    result["steady_operation"] = steady

    # No measured tension is used here.
    result["monitoring_eligible"] = (
        forward & steady
    )

    result["target_available"] = (
        result["tension"].notna()
    )

    result["fitting_eligible"] = (

        result["monitoring_eligible"]

        & result["target_available"]
    )

    result["observed_regime"] = (
        classify_tension_regimes(
            result["tension"],
            config,
        )
    )

    return result


# ============================================================
# 5. Model input support
# ============================================================

def model_input_columns(model_id):

    if model_id not in MODEL_TERMS:

        raise ValueError(
            f"Unknown model: {model_id}"
        )

    return [
        name
        for name in MODEL_TERMS[model_id]
        if name != "intercept"
    ]


def build_design_matrix(
    data,
    model_id,
):

    terms = MODEL_TERMS[model_id]

    arrays = []

    for term in terms:

        if term == "intercept":

            arrays.append(
                np.ones(
                    len(data),
                    dtype=float,
                )
            )

        else:

            arrays.append(
                data[term].to_numpy(
                    dtype=float
                )
            )

    return np.column_stack(arrays)


def model_eligibility(
    data,
    model_id,
    require_target=False,
    matched_vision=False,
):

    eligible = data[
        "monitoring_eligible"
    ].copy()

    for name in model_input_columns(
        model_id
    ):

        eligible &= np.isfinite(
            data[name]
        )

    if (
        model_id == "T5"
        or matched_vision
        or (
            model_id == "T4M"
            and require_target
        )
    ):

        eligible &= data[
            "vision_available"
        ]

        eligible &= data[
            "vision_count"
        ].notna()

    if require_target:

        eligible &= data[
            "target_available"
        ]

    return eligible.astype(bool)


def build_input_support(
    data,
    input_columns,
):

    return {

        name: {

            "minimum": float(
                data[name].min()
            ),

            "maximum": float(
                data[name].max()
            ),
        }

        for name in input_columns
    }


def outside_training_support(
    data,
    support,
):

    outside = pd.Series(
        False,
        index=data.index,
    )

    for name, bounds in support.items():

        outside |= (

            data[name].lt(
                bounds["minimum"]
            )

            | data[name].gt(
                bounds["maximum"]
            )
        )

    return outside


# ============================================================
# 6. Frozen tension regression model
# ============================================================

@dataclass(frozen=True)
class TensionReferenceModel:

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
        ):

            payload[key] = tuple(
                payload[key]
            )

        return cls(**payload)


# ============================================================
# 7. Robust regression estimation
# ============================================================

def fit_tension_reference(
    data,
    model_id,
    config,
):

    require_partition(
        data,
        "train",
    )

    settings = config.get(
        "fitting",
        {},
    )

    minimum_observations = int(
        settings.get(
            "minimum_training_observations",
            100,
        )
    )

    eligible = model_eligibility(

        data,

        model_id,

        require_target=True,
    )

    fitting_data = data.loc[
        eligible
    ].copy()

    X = build_design_matrix(
        fitting_data,
        model_id,
    )

    y = fitting_data[
        "tension"
    ].to_numpy(dtype=float)

    if len(y) < minimum_observations:

        raise ValueError(
            f"{model_id}: insufficient training support."
        )

    if not (
        np.isfinite(X).all()
        and np.isfinite(y).all()
    ):

        raise ValueError(
            "Nonfinite fitting inputs."
        )

    # T1 uses a direct robust median.
    if model_id == "T1":

        coefficients = np.array([
            np.median(y)
        ])

        rank = 1

        condition_number = 1.0

        scale = None

        scale_method = "direct_median"

        evaluations = 0

        converged = True

    else:

        column_scale = np.sqrt(
            np.mean(X ** 2, axis=0)
        )

        if np.any(
            ~np.isfinite(column_scale)
            | (column_scale <= 0)
        ):

            raise ValueError(
                f"{model_id}: degenerate design matrix."
            )

        X_scaled = X / column_scale

        rank = int(
            np.linalg.matrix_rank(
                X_scaled
            )
        )

        condition_number = float(
            np.linalg.cond(
                X_scaled
            )
        )

        maximum_condition = float(
            settings.get(
                "maximum_condition_number",
                1000000.0,
            )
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
                f"{model_id}: poorly conditioned matrix."
            )

        initial, *_ = np.linalg.lstsq(
            X_scaled,
            y,
            rcond=None,
        )

        initial_residual = (
            y - X_scaled @ initial
        )

        scale_report = (
            robust_location_scale(

                initial_residual,

                minimum_observations=2,

                allow_iqr_fallback=True,
            )
        )

        scale = scale_report["scale"]

        scale_method = scale_report[
            "method"
        ]

        tolerance = (

            100

            * np.finfo(float).eps

            * max(
                1.0,
                float(np.max(np.abs(y))),
            )
        )

        if np.max(
            np.abs(initial_residual)
        ) <= tolerance:

            coefficients = (
                initial / column_scale
            )

            scale = None

            scale_method = "exact_solution"

            evaluations = 0

            converged = True

        else:

            if scale is None:

                raise ValueError(
                    f"{model_id}: unavailable "
                    "robust optimization scale."
                )

            delta = float(
                settings.get(
                    "huber_delta",
                    1.345,
                )
            )

            maximum_evaluations = int(
                settings.get(
                    "maximum_function_evaluations",
                    5000,
                )
            )

            def residual_function(parameters):

                return (
                    X_scaled @ parameters - y
                ) / scale

            def jacobian_function(parameters):

                return X_scaled / scale

            solution = least_squares(

                residual_function,

                x0=initial,

                jac=jacobian_function,

                loss="huber",

                f_scale=delta,

                max_nfev=maximum_evaluations,

                x_scale="jac",
            )

            if not solution.success:

                raise RuntimeError(
                    f"{model_id}: {solution.message}"
                )

            coefficients = (
                solution.x / column_scale
            )

            evaluations = int(
                solution.nfev
            )

            converged = bool(
                solution.success
            )

    if not np.isfinite(
        coefficients
    ).all():

        raise RuntimeError(
            "Nonfinite fitted coefficients."
        )

    expected = X @ coefficients

    minimum_prediction = float(
        settings.get(
            "minimum_prediction_n",
            0.0,
        )
    )

    expected = np.where(

        expected > minimum_prediction,

        expected,

        np.nan,
    )

    support = build_input_support(

        fitting_data,

        model_input_columns(model_id),
    )

    return TensionReferenceModel(

        model_id=model_id,

        parameter_names=MODEL_TERMS[
            model_id
        ],

        coefficients=tuple(
            float(v)
            for v in coefficients
        ),

        training_rows=len(fitting_data),

        training_dates=tuple(
            sorted(
                fitting_data["date"].unique()
            )
        ),

        input_support=support,

        matrix_rank=rank,

        condition_number=condition_number,

        optimization_scale=scale,

        optimization_scale_method=scale_method,

        function_evaluations=evaluations,

        converged=converged,

        training_metrics=regression_metrics(
            y,
            expected,
        ),
    )


# ============================================================
# 8. Regression prediction and residuals
# ============================================================

def predict_tension_reference(
    model,
    data,
    config,
):

    eligible = model_eligibility(

        data,

        model.model_id,

        require_target=False,
    )

    outside = outside_training_support(

        data,

        model.input_support,
    )

    extrapolation = (
        eligible & outside
    )

    supported = eligible.copy()

    if config.get(
        "support",
        {},
    ).get(
        "abstain_on_extrapolation",
        True,
    ):

        supported &= ~outside

    X = build_design_matrix(
        data,
        model.model_id,
    )

    expected_raw = X @ np.asarray(
        model.coefficients,
        dtype=float,
    )

    minimum_prediction = float(
        config.get(
            "fitting",
            {},
        ).get(
            "minimum_prediction_n",
            0.0,
        )
    )

    invalid = (

        supported

        & (
            ~np.isfinite(expected_raw)

            | (expected_raw <= minimum_prediction)
        )
    )

    prediction_available = (
        supported & ~invalid
    )

    expected = pd.Series(

        expected_raw,

        index=data.index,

        dtype=float,

    ).where(prediction_available)

    residual_available = (

        prediction_available

        & data["target_available"]
    )

    residual = (
        data["tension"] - expected
    ).where(residual_available)

    return pd.DataFrame({

        "expected_tension_n": expected,

        "residual_n": residual,

        "absolute_residual_n": residual.abs(),

        "input_eligible_flag": eligible,

        "target_available_flag": (
            data["target_available"]
        ),

        "prediction_available_flag": (
            prediction_available
        ),

        "residual_available_flag": (
            residual_available
        ),

        "extrapolation_flag": (

            extrapolation.astype(
                "boolean"
            ).where(eligible)
        ),

        "invalid_prediction_flag": invalid,

    }, index=data.index)


# ============================================================
# 9. Chronological model selection
# ============================================================

def date_macro_mae(
    data,
    prediction,
):

    daily = prediction[
        "absolute_residual_n"
    ].groupby(
        data["date"]
    ).mean().dropna()

    if daily.empty:

        return None

    return float(daily.mean())


def select_primary_model(
    train,
    config,
):

    require_partition(
        train,
        "train",
    )

    folds = create_expanding_folds(
        train,
        config,
    )

    settings = config.get(
        "model_selection",
        {},
    )

    minimum_rows = int(
        settings.get(
            "minimum_validation_observations",
            100,
        )
    )

    minimum_coverage = float(
        settings.get(
            "minimum_validation_coverage",
            0.8,
        )
    )

    required_improvement = float(
        settings.get(
            "relative_improvement_required",
            0.01,
        )
    )

    # All candidates use the same validation
    # context for fair equation comparison.
    records = []

    stored = {}

    valid_candidates = set(
        PRIMARY_MODELS
    )

    for fold_id, fitting, validation in folds:

        base_eligible = model_eligibility(

            validation,

            "T4",

            require_target=True,
        )

        eligible_count = int(
            base_eligible.sum()
        )

        stored[fold_id] = {
            "data": validation,
            "eligible": base_eligible,
            "predictions": {},
        }

        for model_id in PRIMARY_MODELS:

            try:

                model = fit_tension_reference(

                    fitting,

                    model_id,

                    config,
                )

                prediction = (
                    predict_tension_reference(

                        model,

                        validation,

                        config,
                    )
                )

                scored = (

                    base_eligible

                    & prediction[
                        "residual_available_flag"
                    ]
                )

                count = int(scored.sum())

                coverage = (

                    count / eligible_count

                    if eligible_count

                    else 0.0
                )

                valid = (

                    count >= minimum_rows

                    and coverage >= minimum_coverage
                )

                if not valid:

                    valid_candidates.discard(
                        model_id
                    )

                stored[fold_id][
                    "predictions"
                ][model_id] = prediction

                records.append({

                    "fold": fold_id,

                    "model_id": model_id,

                    "training_dates": (
                        fitting["date"].nunique()
                    ),

                    "validation_dates": (
                        validation["date"].nunique()
                    ),

                    "eligible_rows": eligible_count,

                    "scored_rows": count,

                    "coverage": coverage,

                    "valid_fold": valid,

                    "error": None,
                })

            except (
                ValueError,
                RuntimeError,
            ) as error:

                valid_candidates.discard(
                    model_id
                )

                records.append({

                    "fold": fold_id,

                    "model_id": model_id,

                    "training_dates": (
                        fitting["date"].nunique()
                    ),

                    "validation_dates": (
                        validation["date"].nunique()
                    ),

                    "eligible_rows": eligible_count,

                    "scored_rows": 0,

                    "coverage": 0.0,

                    "valid_fold": False,

                    "error": str(error),
                })

    report = pd.DataFrame(records)

    report["common_scored_rows"] = 0

    report["common_coverage"] = np.nan

    report["common_date_macro_mae"] = np.nan

    if not valid_candidates:

        return None, report, {

            "status": "selection_failed",

            "reason": (
                "No candidate passed every fold."
            ),
        }

    daily_scores = {
        model_id: []
        for model_id in valid_candidates
    }

    for fold_id, fold in stored.items():

        validation = fold["data"]

        common = fold[
            "eligible"
        ].copy()

        for model_id in valid_candidates:

            common &= fold[
                "predictions"
            ][model_id][
                "residual_available_flag"
            ]

        count = int(common.sum())

        denominator = int(
            fold["eligible"].sum()
        )

        coverage = (

            count / denominator

            if denominator

            else 0.0
        )

        if (
            count < minimum_rows

            or coverage < minimum_coverage
        ):

            return None, report, {

                "status": "selection_failed",

                "reason": (
                    f"Insufficient common support "
                    f"in fold {fold_id}."
                ),
            }

        for model_id in valid_candidates:

            prediction = fold[
                "predictions"
            ][model_id]

            daily = prediction.loc[
                common,
                "absolute_residual_n",
            ].groupby(

                validation.loc[
                    common,
                    "date",
                ]

            ).mean().dropna()

            daily_scores[
                model_id
            ].extend(
                daily.tolist()
            )

            row = (

                report["fold"].eq(fold_id)

                & report["model_id"].eq(model_id)
            )

            report.loc[
                row,
                "common_scored_rows",
            ] = count

            report.loc[
                row,
                "common_coverage",
            ] = coverage

            report.loc[
                row,
                "common_date_macro_mae",
            ] = float(daily.mean())

    # Each scored validation date receives
    # equal weight, rather than each fold.
    scores = {

        model_id: float(
            np.mean(values)
        )

        for model_id, values in daily_scores.items()

        if values
    }

    if not scores:

        return None, report, {

            "status": "selection_failed",

            "reason": "No valid daily scores.",
        }

    ordered = [
        model_id
        for model_id in PRIMARY_MODELS
        if model_id in scores
    ]

    selected = ordered[0]

    for candidate in ordered[1:]:

        current_score = scores[selected]

        if current_score <= 0:

            continue

        improvement = (

            1

            - scores[candidate] / current_score
        )

        if improvement >= required_improvement:

            selected = candidate

    report["selected"] = report[
        "model_id"
    ].eq(selected)

    return selected, report, {

        "status": "selected",

        "selected_model": selected,

        "candidate_scores": scores,

        "selection_scope": "training_only",

        "equal_validation_date_weighting": True,

        "common_validation_support": True,

        "required_relative_improvement": (
            required_improvement
        ),
    }


# ============================================================
# 10. Residual calibration
# ============================================================

def calibrate_tension_residuals(
    data,
    prediction,
    config,
):

    require_partition(
        data,
        "calibration",
    )

    if not data.index.equals(
        prediction.index
    ):

        raise ValueError(
            "Calibration index mismatch."
        )

    settings = config.get(
        "calibration",
        {},
    )

    calibration = robust_location_scale(

        prediction["residual_n"],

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

            prediction["residual_n"]

            - calibration["center"]

        ) / calibration["scale"]

        for q, name in (

            (0.95, "absolute_z_q95"),

            (0.99, "absolute_z_q99"),

            (0.999, "absolute_z_q999"),
        ):

            calibration[name] = float(
                z.abs().quantile(q)
            )

    return calibration


def apply_residual_calibration(
    prediction,
    calibration,
):

    result = prediction.copy()

    if calibration["status"] == "calibrated":

        result["standardized_residual"] = (

            result["residual_n"]

            - calibration["center"]

        ) / calibration["scale"]

    else:

        result["standardized_residual"] = (
            np.nan
        )

    result[
        "absolute_standardized_residual"
    ] = result[
        "standardized_residual"
    ].abs()

    result[
        "standardized_residual_available_flag"
    ] = result[
        "standardized_residual"
    ].notna()

    return result


# ============================================================
# 11. Independent regime classifier
# ============================================================

def classifier_eligibility(
    data,
    require_target=False,
):

    eligible = data[
        "monitoring_eligible"
    ].copy()

    for name in CLASSIFIER_INPUTS:

        eligible &= np.isfinite(
            data[name]
        )

    if require_target:

        eligible &= data[
            "observed_regime"
        ].notna()

    return eligible.astype(bool)


def fit_regime_classifier(
    train,
    config,
):

    require_partition(
        train,
        "train",
    )

    settings = config.get(
        "regime_classifier",
        {},
    )

    eligible = classifier_eligibility(

        train,

        require_target=True,
    )

    fitting = train.loc[
        eligible
    ].copy()

    minimum_rows = int(
        settings.get(
            "minimum_class_observations",
            100,
        )
    )

    minimum_dates = int(
        settings.get(
            "minimum_class_dates",
            3,
        )
    )

    class_records = []

    supported_classes = []

    for regime in REGIME_NAMES:

        subset = fitting.loc[

            fitting[
                "observed_regime"
            ].eq(regime).fillna(False)
        ]

        count = len(subset)

        dates = subset[
            "date"
        ].nunique()

        supported = (

            count >= minimum_rows

            and dates >= minimum_dates
        )

        if supported:

            supported_classes.append(
                regime
            )

        class_records.append({

            "regime": regime,

            "regime_name": REGIME_NAMES[regime],

            "training_rows": count,

            "training_dates": dates,

            "supported": supported,
        })

    report = pd.DataFrame(
        class_records
    )

    if len(supported_classes) < 2:

        return None, {

            "status": "insufficient_class_support",

            "supported_classes": supported_classes,

        }, report

    # Do not silently force unsupported classes
    # into another tension regime.
    fitting = fitting.loc[

        fitting[
            "observed_regime"
        ].isin(supported_classes)
    ]

    classifier = RandomForestClassifier(

        n_estimators=int(
            settings.get(
                "n_estimators",
                150,
            )
        ),

        max_depth=int(
            settings.get(
                "max_depth",
                8,
            )
        ),

        min_samples_leaf=int(
            settings.get(
                "min_samples_leaf",
                100,
            )
        ),

        random_state=int(
            settings.get(
                "random_state",
                42,
            )
        ),

        n_jobs=int(
            settings.get(
                "n_jobs",
                -1,
            )
        ),

        # Natural training class distribution.
        # No artificial class balancing.
        class_weight=None,
    )

    classifier.fit(

        fitting[
            list(CLASSIFIER_INPUTS)
        ],

        fitting[
            "observed_regime"
        ].astype(int),
    )

    metadata = {

        "status": "fitted",

        "training_rows": len(fitting),

        "training_dates": int(
            fitting["date"].nunique()
        ),

        "supported_classes": [
            int(v)
            for v in classifier.classes_
        ],

        "input_columns": list(
            CLASSIFIER_INPUTS
        ),

        "input_support": build_input_support(

            fitting,

            CLASSIFIER_INPUTS,
        ),

        "probabilities_calibrated": False,

        "training_partition": "train",
    }

    return classifier, metadata, report


def predict_tension_regimes(
    classifier,
    metadata,
    data,
    config,
):

    eligible = classifier_eligibility(
        data
    )

    outside = outside_training_support(

        data,

        metadata["input_support"],
    )

    supported = eligible.copy()

    if config.get(
        "support",
        {},
    ).get(
        "abstain_on_extrapolation",
        True,
    ):

        supported &= ~outside

    probability = np.full(
        (len(data), 3),
        np.nan,
    )

    positions = np.flatnonzero(
        supported.to_numpy()
    )

    if len(positions):

        raw_probability = (
            classifier.predict_proba(

                data.loc[
                    supported,
                    list(CLASSIFIER_INPUTS),
                ]
            )
        )

        for j, regime in enumerate(
            classifier.classes_
        ):

            probability[
                positions,
                int(regime),
            ] = raw_probability[:, j]

    confidence = pd.Series(

        np.nan,

        index=data.index,

        dtype=float,
    )

    predicted = pd.Series(

        pd.NA,

        index=data.index,

        dtype="Int64",
    )

    if len(positions):

        predicted.loc[supported] = (

            classifier.classes_[
                np.argmax(
                    raw_probability,
                    axis=1,
                )
            ]
        )

        confidence.loc[supported] = (
            raw_probability.max(axis=1)
        )

    minimum_confidence = float(
        config.get(
            "regime_classifier",
            {},
        ).get(
            "minimum_confidence",
            0.8,
        )
    )

    if not 0 <= minimum_confidence <= 1:

        raise ValueError(
            "Invalid confidence threshold."
        )

    confident = (

        supported

        & confidence.ge(
            minimum_confidence
        )
    )

    expected_regime = predicted.where(
        confident
    )

    observed = data[
        "observed_regime"
    ]

    observed_class_supported = observed.isin(
        metadata["supported_classes"]
    )

    disagreement_available = (

        confident

        & observed.notna()

        & observed_class_supported
    )

    disagreement = (

        expected_regime.ne(observed)

        .astype("boolean")

        .where(disagreement_available)
    )

    return pd.DataFrame({

        "probability_near_zero": probability[:, 0],

        "probability_intermediate": probability[:, 1],

        "probability_elevated": probability[:, 2],

        "predicted_regime": predicted,

        "expected_regime": expected_regime,

        "maximum_probability": confidence,

        "input_eligible_flag": eligible,

        "prediction_available_flag": supported,

        "confident_prediction_flag": confident,

        "extrapolation_flag": (

            (eligible & outside)

            .astype("boolean")

            .where(eligible)
        ),

        "observed_class_supported_flag": (
            observed_class_supported
        ),

        "regime_disagreement_flag": disagreement,

        "regime_disagreement_available_flag": (
            disagreement_available
        ),

    }, index=data.index)


# ============================================================
# 12. Classifier evaluation
# ============================================================

def evaluate_regime_classifier(
    data,
    prediction,
    metadata,
):

    labels = metadata[
        "supported_classes"
    ]

    observed_available = data[
        "observed_regime"
    ].notna()

    supported_target = data[
        "observed_regime"
    ].isin(labels)

    records = []

    confusion_records = []

    for mode in (
        "all_predictions",
        "confident_predictions",
    ):

        availability_column = (

            "prediction_available_flag"

            if mode == "all_predictions"

            else "confident_prediction_flag"
        )

        predicted_column = (

            "predicted_regime"

            if mode == "all_predictions"

            else "expected_regime"
        )

        valid = (

            observed_available

            & supported_target

            & prediction[
                availability_column
            ]
        )

        count = int(valid.sum())

        total = int(
            observed_available.sum()
        )

        row = {

            "mode": mode,

            "total_rows": len(data),

            "observed_regime_rows": total,

            "unsupported_observed_class_rows": int(

                (
                    observed_available

                    & ~supported_target
                ).sum()
            ),

            "scored_rows": count,

            "coverage_pct": (

                100 * count / total

                if total

                else None
            ),

            "accuracy": None,

            "balanced_accuracy": None,

            "macro_f1": None,

            "log_loss": None,
        }

        if count:

            y = data.loc[
                valid,
                "observed_regime",
            ].astype(int)

            p = prediction.loc[
                valid,
                predicted_column,
            ].astype(int)

            probability_columns = [

                f"probability_{REGIME_NAMES[c]}"

                for c in labels
            ]

            probabilities = prediction.loc[
                valid,
                probability_columns,
            ].to_numpy(dtype=float)

            row.update({

                "accuracy": float(
                    accuracy_score(y, p)
                ),

                "balanced_accuracy": float(
                    balanced_accuracy_score(y, p)
                ),

                "macro_f1": float(

                    f1_score(

                        y,

                        p,

                        labels=labels,

                        average="macro",

                        zero_division=0,
                    )
                ),

                "log_loss": float(

                    log_loss(

                        y,

                        probabilities,

                        labels=labels,
                    )
                ),
            })

            matrix = confusion_matrix(

                y,

                p,

                labels=labels,
            )

            for i, actual in enumerate(labels):

                for j, expected in enumerate(labels):

                    confusion_records.append({

                        "mode": mode,

                        "actual_regime": (
                            REGIME_NAMES[actual]
                        ),

                        "predicted_regime": (
                            REGIME_NAMES[expected]
                        ),

                        "observations": int(
                            matrix[i, j]
                        ),
                    })

        records.append(row)

    return (

        pd.DataFrame(records),

        pd.DataFrame(confusion_records),
    )


# ============================================================
# 13. Common-support regression comparison
# ============================================================

def compare_tension_models(
    data,
    prediction_a,
    prediction_b,
    model_a,
    model_b,
):

    common = (

        prediction_a[
            "residual_available_flag"
        ]

        & prediction_b[
            "residual_available_flag"
        ]
    )

    observed = data.loc[
        common,
        "tension",
    ]

    metrics_a = regression_metrics(

        observed,

        prediction_a.loc[
            common,
            "expected_tension_n",
        ],
    )

    metrics_b = regression_metrics(

        observed,

        prediction_b.loc[
            common,
            "expected_tension_n",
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

        "relative_mae_improvement_pct": (
            improvement
        ),
    }