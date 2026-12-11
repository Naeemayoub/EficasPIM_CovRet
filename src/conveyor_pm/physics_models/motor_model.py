
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import pandas as pd

from scipy.optimize import lsq_linear


# ============================================================
# 1. Model definitions
# ============================================================

MODEL_TARGETS = {
    "M1": "voltage",
    "M2": "speed",
    "M3A": "current",
    "M3B": "current",
}


MODEL_EQUATIONS = {
    "M1": ("proportional", "affine"),
    "M2": ("proportional", "affine"),
    "M3A": ("affine", "quadratic"),
    "M3B": ("affine_tension", "quadratic_tension"),
}


EQUATION_TERMS = {
    "proportional": ("frequency",),
    "affine": ("intercept", "frequency"),
    "quadratic": (
        "intercept",
        "frequency",
        "frequency_squared",
    ),
    "affine_tension": (
        "intercept",
        "frequency",
        "tension",
    ),
    "quadratic_tension": (
        "intercept",
        "frequency",
        "frequency_squared",
        "tension",
    ),
}


DEFAULT_COLUMNS = {
    "timestamp": "timestamp",
    "segment": "segment_id",
    "date": "acquisition_date",
    "partition": "reference_partition",
    "frequency": "motor_frequency_hz_valid",
    "voltage": "motor_voltage_v_valid",
    "speed": "motor_speed_rpm_valid",
    "current": "motor_current_a_valid",
    "tension": "belt_tension_n_valid",
}


# ============================================================
# 2. Numerical utilities
# ============================================================

def finite_numeric(series: pd.Series) -> pd.Series:
    return (
        pd.to_numeric(series, errors="coerce")
        .astype(float)
        .replace([np.inf, -np.inf], np.nan)
    )


def robust_scale(
    values: np.ndarray,
    iqr_fallback: bool = True,
) -> tuple[float, str]:

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if values.size == 0:
        return np.nan, "unavailable"

    center = np.median(values)

    mad = np.median(
        np.abs(values - center)
    )

    scale = 1.4826 * mad

    if scale > 0:
        return float(scale), "mad"

    if iqr_fallback:
        q25, q75 = np.quantile(
            values,
            [0.25, 0.75],
        )

        scale = (q75 - q25) / 1.349

        if scale > 0:
            return float(scale), "iqr"

    return 0.0, "zero_scale"


def huber_weights(
    residuals: np.ndarray,
    scale: float,
    delta: float = 1.345,
) -> np.ndarray:

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Scale must be positive.")

    if delta <= 0:
        raise ValueError("Huber delta must be positive.")

    standardized = np.abs(
        np.asarray(residuals, dtype=float) / scale
    )

    weights = np.ones_like(standardized)

    mask = standardized > delta

    weights[mask] = (
        delta / standardized[mask]
    )

    return weights


# ============================================================
# 3. Prepare reference data
# ============================================================

def prepare_motor_reference_data(
    df: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:

    columns = {
        **DEFAULT_COLUMNS,
        **config.get("columns", {}),
    }

    eligibility = config.get("eligibility", {})

    required = list(columns.values())

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise KeyError(
            f"Missing reference columns: {missing}"
        )

    if not df.index.is_unique:
        raise ValueError(
            "Reference input index must be unique."
        )

    result = pd.DataFrame(index=df.index)

    result["timestamp"] = pd.to_datetime(
        df[columns["timestamp"]],
        utc=True,
        errors="raise",
    )

    result["segment"] = df[columns["segment"]]

    result["date"] = pd.to_datetime(
        df[columns["date"]],
        errors="raise",
    ).dt.strftime("%Y-%m-%d")

    result["partition"] = (
        df[columns["partition"]].astype(str)
    )

    if result[
        ["timestamp", "segment", "date"]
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

    valid_partitions = {
        "train",
        "calibration",
        "evaluation",
    }

    if set(result["partition"]) != valid_partitions:
        raise ValueError(
            "Expected train, calibration and evaluation."
        )

    for identifier in ("date", "segment"):
        partition_counts = (
            result.groupby(identifier)["partition"]
            .nunique()
        )

        if partition_counts.gt(1).any():
            raise ValueError(
                f"Partition overlap in {identifier}."
            )

    train_end = result.loc[
        result["partition"].eq("train"),
        "timestamp",
    ].max()

    cal_start = result.loc[
        result["partition"].eq("calibration"),
        "timestamp",
    ].min()

    cal_end = result.loc[
        result["partition"].eq("calibration"),
        "timestamp",
    ].max()

    eval_start = result.loc[
        result["partition"].eq("evaluation"),
        "timestamp",
    ].min()

    if not (
        train_end < cal_start
        and cal_end < eval_start
    ):
        raise ValueError(
            "Chronological partition order is invalid."
        )

    for name in (
        "frequency",
        "voltage",
        "speed",
        "current",
        "tension",
    ):
        result[name] = finite_numeric(
            df[columns[name]]
        )

    result.loc[
        result["voltage"] < 0,
        "voltage",
    ] = np.nan

    result.loc[
        result["current"] < 0,
        "current",
    ] = np.nan

    result.loc[
        result["tension"] <= 0,
        "tension",
    ] = np.nan

    ordered = result.sort_values(
        ["segment", "timestamp"],
        kind="stable",
    ).copy()

    groups = ordered.groupby(
        "segment",
        sort=False,
    )

    dt = (
        groups["timestamp"]
        .diff()
        .dt.total_seconds()
    )

    previous_speed = groups["speed"].shift(1)

    sampling_interval = float(
        eligibility.get(
            "sampling_interval_seconds",
            1.0,
        )
    )

    consecutive = pd.Series(
        np.isclose(
            dt,
            sampling_interval,
            rtol=0,
            atol=1e-6,
        ),
        index=ordered.index,
    )

    gradient = (
        ordered["speed"].abs()
        - previous_speed.abs()
    ) / dt

    gradient = gradient.where(
        consecutive
        & previous_speed.notna()
        & ordered["speed"].notna()
    )

    result["speed_gradient_rpm_s"] = (
        gradient.reindex(result.index)
    )

    minimum_frequency = float(
        eligibility.get(
            "minimum_frequency_hz",
            0.5,
        )
    )

    minimum_speed = float(
        eligibility.get(
            "minimum_motor_speed_rpm",
            5.0,
        )
    )

    maximum_gradient = float(
        eligibility.get(
            "maximum_speed_gradient_rpm_s",
            10.0,
        )
    )

    result["forward_operation"] = (
        result["frequency"].ge(minimum_frequency)
        & result["speed"].gt(minimum_speed)
    )

    result["steady_operation"] = (
        result["speed_gradient_rpm_s"]
        .abs()
        .lt(maximum_gradient)
    )

    result["operating_eligible"] = (
        result["forward_operation"]
        & result["steady_operation"]
    )

    return result


# ============================================================
# 4. Design matrices
# ============================================================

def build_design_matrix(
    data: pd.DataFrame,
    equation: str,
) -> tuple[np.ndarray, tuple[str, ...]]:

    if equation not in EQUATION_TERMS:
        raise ValueError(
            f"Unknown equation: {equation}"
        )

    terms = EQUATION_TERMS[equation]

    values = {
        "intercept": np.ones(len(data)),
        "frequency": data["frequency"].to_numpy(
            dtype=float
        ),
        "frequency_squared": (
            data["frequency"].to_numpy(dtype=float)
            ** 2
        ),
    }

    if "tension" in terms:
        values["tension"] = data[
            "tension"
        ].to_numpy(dtype=float)

    matrix = np.column_stack(
        [values[term] for term in terms]
    )

    return matrix, terms


def model_input_columns(
    model_id: str,
) -> list[str]:

    if model_id not in MODEL_TARGETS:
        raise ValueError(
            f"Unknown model: {model_id}"
        )

    if model_id == "M3B":
        return ["frequency", "tension"]

    return ["frequency"]


def model_eligibility(
    data: pd.DataFrame,
    model_id: str,
    require_target: bool = True,
) -> pd.Series:

    required = model_input_columns(model_id)

    if require_target:
        required = [
            *required,
            MODEL_TARGETS[model_id],
        ]

    mask = (
        data["operating_eligible"]
        .fillna(False)
        .astype(bool)
    )

    for column in required:
        mask = (
            mask
            & data[column].notna()
            & np.isfinite(data[column])
        )

    if model_id == "M3B":
        mask &= data["tension"].gt(0)

    return mask


def coefficient_bounds(
    model_id: str,
    terms: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:

    lower = np.full(
        len(terms),
        -np.inf,
    )

    upper = np.full(
        len(terms),
        np.inf,
    )

    for index, term in enumerate(terms):

        if model_id == "M1":
            if term in ("intercept", "frequency"):
                lower[index] = 0.0

        elif model_id == "M2":
            if term == "frequency":
                lower[index] = 0.0

    return lower, upper


# ============================================================
# 5. Robust constrained estimation
# ============================================================

def fit_huber_irls(
    X: np.ndarray,
    y: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    delta: float = 1.345,
    maximum_iterations: int = 100,
    tolerance: float = 1e-7,
    minimum_scale: float = 1e-3,
    maximum_condition_number: float = 1e6,
) -> dict[str, Any]:

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    if X.ndim != 2 or y.ndim != 1:
        raise ValueError(
            "Invalid regression dimensions."
        )

    if X.shape[0] != y.size:
        raise ValueError(
            "X and y lengths differ."
        )

    if not (
        np.isfinite(X).all()
        and np.isfinite(y).all()
    ):
        raise ValueError(
            "Nonfinite fitting observations."
        )

    if (
        maximum_iterations < 1
        or minimum_scale <= 0
        or tolerance <= 0
        or delta <= 0
    ):
        raise ValueError(
            "Invalid fitting parameters."
        )

    # Scale columns without centering.
    # This preserves the physical intercept
    # and coefficient sign constraints.

    column_scales = np.sqrt(
        np.mean(X ** 2, axis=0)
    )

    if np.any(column_scales <= 0):
        raise ValueError(
            "Zero-information design column."
        )

    X_scaled = X / column_scales

    rank = int(
        np.linalg.matrix_rank(X_scaled)
    )

    condition_number = float(
        np.linalg.cond(X_scaled)
    )

    if rank < X.shape[1]:
        raise ValueError(
            "Rank-deficient design matrix."
        )

    if condition_number > maximum_condition_number:
        raise ValueError(
            "Design matrix is poorly conditioned."
        )

    scaled_lower = (
        lower_bounds * column_scales
    )

    scaled_upper = (
        upper_bounds * column_scales
    )

    initial = lsq_linear(
        X_scaled,
        y,
        bounds=(
            scaled_lower,
            scaled_upper,
        ),
        method="trf",
        tol=tolerance,
    )

    if not initial.success:
        raise RuntimeError(
            "Initial bounded fit failed."
        )

    beta = initial.x

    initial_residuals = (
        y - X_scaled @ beta
    )

    estimated_scale, scale_method = robust_scale(
        initial_residuals
    )

    scale = max(
        float(estimated_scale),
        minimum_scale,
    )

    converged = False

    for iteration in range(
        1,
        maximum_iterations + 1,
    ):

        residuals = (
            y - X_scaled @ beta
        )

        weights = huber_weights(
            residuals,
            scale=scale,
            delta=delta,
        )

        sqrt_weights = np.sqrt(weights)

        weighted_X = (
            X_scaled
            * sqrt_weights[:, None]
        )

        weighted_y = y * sqrt_weights

        fit = lsq_linear(
            weighted_X,
            weighted_y,
            bounds=(
                scaled_lower,
                scaled_upper,
            ),
            method="trf",
            tol=tolerance,
        )

        if not fit.success:
            raise RuntimeError(
                "Weighted bounded fit failed."
            )

        beta_new = fit.x

        change = (
            np.linalg.norm(beta_new - beta)
            / max(
                1.0,
                np.linalg.norm(beta),
            )
        )

        beta = beta_new

        if change <= tolerance:
            converged = True
            break

    coefficients = beta / column_scales

    residuals = y - X @ coefficients

    final_weights = huber_weights(
        residuals,
        scale,
        delta,
    )

    return {
        "coefficients": coefficients,
        "converged": converged,
        "iterations": iteration,
        "rank": rank,
        "condition_number": condition_number,
        "optimization_scale": scale,
        "optimization_scale_method": scale_method,
        "optimization_scale_floor_used": bool(
            estimated_scale < minimum_scale
        ),
        "mean_huber_weight": float(
            final_weights.mean()
        ),
        "downweighted_fraction": float(
            np.mean(final_weights < 1.0)
        ),
    }


# ============================================================
# 6. Frozen reference model
# ============================================================

@dataclass
class MotorReferenceModel:

    model_id: str
    equation: str
    target: str

    terms: list[str]
    coefficients: list[float]

    training_rows: int
    training_dates: int

    input_ranges: dict
    diagnostics: dict

    calibration: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(
        cls,
        payload: dict,
    ) -> "MotorReferenceModel":

        return cls(**payload)

    def predict(
        self,
        data: pd.DataFrame,
        allow_extrapolation: bool = False,
    ) -> pd.DataFrame:

        result = pd.DataFrame(
            index=data.index
        )

        eligible = model_eligibility(
            data,
            self.model_id,
            require_target=False,
        )

        supported = eligible.copy()

        for column, bounds in (
            self.input_ranges.items()
        ):

            supported &= (
                data[column].ge(bounds["minimum"])
                & data[column].le(bounds["maximum"])
            )

        prediction_mask = (
            eligible
            if allow_extrapolation
            else supported
        )

        prediction = pd.Series(
            np.nan,
            index=data.index,
            dtype=float,
        )

        if prediction_mask.any():

            X, terms = build_design_matrix(
                data.loc[prediction_mask],
                self.equation,
            )

            if list(terms) != self.terms:
                raise ValueError(
                    "Model term order mismatch."
                )

            prediction.loc[prediction_mask] = (
                X @ np.asarray(
                    self.coefficients,
                    dtype=float,
                )
            )

        # Negative predicted voltage, speed
        # or current is physically inadmissible.

        invalid_prediction = (
            prediction.notna()
            & (
                prediction.lt(0)
                | ~np.isfinite(prediction)
            )
        )

        prediction = prediction.mask(
            invalid_prediction
        )

        observed = data[self.target]

        residual = observed - prediction

        result["observed"] = observed
        result["expected"] = prediction
        result["residual"] = residual

        result["input_eligible"] = eligible

        result["within_training_range"] = (
            supported
        )

        result["outside_training_range"] = (
            eligible & ~supported
        )

        result["invalid_prediction"] = (
            invalid_prediction
        )

        result["prediction_available"] = (
            prediction.notna()
        )

        result["residual_available"] = (
            residual.notna()
        )

        result["standardized_residual"] = np.nan

        if self.calibration is not None:

            if self.calibration.get(
                "status"
            ) == "calibrated":

                center = self.calibration[
                    "center"
                ]

                scale = self.calibration[
                    "scale"
                ]

                result["standardized_residual"] = (
                    residual - center
                ) / scale

        result["score_available"] = (
            result["standardized_residual"]
            .notna()
        )

        return result


# ============================================================
# 7. Fit one candidate
# ============================================================

def fit_motor_candidate(
    data: pd.DataFrame,
    model_id: str,
    equation: str,
    config: dict,
) -> MotorReferenceModel:

    if not data["partition"].eq("train").all():
        raise ValueError(
            "Model fitting requires training rows only."
        )

    if equation not in MODEL_EQUATIONS[model_id]:
        raise ValueError(
            "Equation is incompatible with model."
        )

    fitting = config.get("fitting", {})

    target = MODEL_TARGETS[model_id]

    eligible = model_eligibility(
        data,
        model_id,
        require_target=True,
    )

    subset = data.loc[eligible]

    minimum_rows = int(
        fitting.get(
            "minimum_training_observations",
            100,
        )
    )

    if len(subset) < minimum_rows:
        raise ValueError(
            f"Insufficient training rows for {model_id}."
        )

    X, terms = build_design_matrix(
        subset,
        equation,
    )

    y = subset[target].to_numpy(
        dtype=float
    )

    lower, upper = coefficient_bounds(
        model_id,
        terms,
    )

    minimum_scale = fitting.get(
        "minimum_scale",
        {},
    ).get(target, 1e-3)

    fitted = fit_huber_irls(
        X=X,
        y=y,
        lower_bounds=lower,
        upper_bounds=upper,
        delta=fitting.get(
            "huber_delta",
            1.345,
        ),
        maximum_iterations=fitting.get(
            "maximum_iterations",
            100,
        ),
        tolerance=fitting.get(
            "convergence_tolerance",
            1e-7,
        ),
        minimum_scale=minimum_scale,
        maximum_condition_number=fitting.get(
            "maximum_condition_number",
            1e6,
        ),
    )

    if not fitted["converged"]:
        raise RuntimeError(
            f"Huber fitting did not converge: "
            f"{model_id}/{equation}"
        )

    input_ranges = {}

    for column in model_input_columns(model_id):

        input_ranges[column] = {
            "minimum": float(
                subset[column].min()
            ),
            "maximum": float(
                subset[column].max()
            ),
        }

    coefficients = fitted.pop(
        "coefficients"
    )

    return MotorReferenceModel(
        model_id=model_id,
        equation=equation,
        target=target,
        terms=list(terms),
        coefficients=coefficients.tolist(),
        training_rows=len(subset),
        training_dates=int(
            subset["date"].nunique()
        ),
        input_ranges=input_ranges,
        diagnostics=fitted,
    )


# ============================================================
# 8. Chronological validation folds
# ============================================================

def chronological_training_folds(
    data: pd.DataFrame,
    initial_training_dates: int = 6,
    validation_dates: int = 3,
) -> list[tuple[list[str], list[str]]]:

    if not data["partition"].eq("train").all():
        raise ValueError(
            "Internal folds must use training only."
        )

    if (
        initial_training_dates < 1
        or validation_dates < 1
    ):
        raise ValueError(
            "Invalid fold configuration."
        )

    dates = sorted(
        data["date"].unique().tolist()
    )

    folds = []

    for boundary in range(
        initial_training_dates,
        len(dates) - validation_dates + 1,
        validation_dates,
    ):

        fit_dates = dates[:boundary]

        valid_dates = dates[
            boundary:
            boundary + validation_dates
        ]

        folds.append(
            (fit_dates, valid_dates)
        )

    if not folds:
        raise ValueError(
            "Insufficient dates for validation."
        )

    return folds


# ============================================================
# 9. Regression metrics
# ============================================================

def regression_metrics(
    observed: pd.Series,
    expected: pd.Series,
) -> dict:

    mask = (
        observed.notna()
        & expected.notna()
        & np.isfinite(observed)
        & np.isfinite(expected)
    )

    y = observed.loc[mask].to_numpy(
        dtype=float
    )

    prediction = expected.loc[mask].to_numpy(
        dtype=float
    )

    if y.size == 0:

        return {
            "observations": 0,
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

    r2 = (
        1.0
        - np.sum(residual ** 2)
        / denominator
        if denominator > 0
        else np.nan
    )

    return {
        "observations": int(y.size),
        "mae": float(
            np.mean(np.abs(residual))
        ),
        "rmse": float(
            np.sqrt(
                np.mean(residual ** 2)
            )
        ),
        "median_absolute_error": float(
            np.median(np.abs(residual))
        ),
        "bias": float(
            np.mean(residual)
        ),
        "r2": float(r2),
    }


# ============================================================
# 10. Training-only model selection
# ============================================================

def select_motor_reference(
    training_data: pd.DataFrame,
    model_id: str,
    config: dict,
) -> tuple[
    MotorReferenceModel,
    pd.DataFrame,
]:

    if not training_data[
        "partition"
    ].eq("train").all():

        raise ValueError(
            "Selection requires training only."
        )

    selection = config.get(
        "model_selection",
        {},
    )

    folds = chronological_training_folds(
        training_data,
        initial_training_dates=selection.get(
            "initial_training_dates",
            6,
        ),
        validation_dates=selection.get(
            "validation_dates",
            3,
        ),
    )

    minimum_observations = int(
        selection.get(
            "minimum_validation_observations",
            100,
        )
    )

    minimum_coverage = float(
        selection.get(
            "minimum_validation_coverage",
            0.8,
        )
    )

    equations = config.get(
        "candidates",
        {},
    ).get(
        model_id,
        {},
    ).get(
        "equations",
        MODEL_EQUATIONS[model_id],
    )

    records = []

    # Store only successful fold predictions.
    fold_predictions = {}

    for fold_number, (
        fit_dates,
        validation_dates,
    ) in enumerate(folds, start=1):

        fit_data = training_data.loc[
            training_data["date"].isin(
                fit_dates
            )
        ]

        validation_data = training_data.loc[
            training_data["date"].isin(
                validation_dates
            )
        ]

        eligible = model_eligibility(
            validation_data,
            model_id,
            require_target=True,
        )

        eligible_count = int(
            eligible.sum()
        )

        for equation in equations:

            record = {
                "model_id": model_id,
                "equation": equation,
                "fold": fold_number,
                "fit_dates": len(fit_dates),
                "validation_dates": len(
                    validation_dates
                ),
                "eligible_rows": eligible_count,
                "status": "failed",
                "error": None,
                "coverage": 0.0,
                "date_macro_mae": np.nan,
                "common_rows": 0,
            }

            try:

                model = fit_motor_candidate(
                    fit_data,
                    model_id,
                    equation,
                    config,
                )

                prediction = model.predict(
                    validation_data,
                    allow_extrapolation=False,
                )

                mask = (
                    eligible
                    & prediction[
                        "residual_available"
                    ]
                )

                coverage = (
                    mask.sum() / eligible_count
                    if eligible_count > 0
                    else 0.0
                )

                record["coverage"] = float(
                    coverage
                )

                record["predicted_rows"] = int(
                    mask.sum()
                )

                if (
                    mask.sum() < minimum_observations
                    or coverage < minimum_coverage
                ):

                    record["status"] = (
                        "insufficient_support"
                    )

                else:

                    record["status"] = "valid"

                    fold_predictions[
                        (fold_number, equation)
                    ] = prediction.loc[
                        mask,
                        ["residual"],
                    ].assign(
                        date=validation_data.loc[
                            mask,
                            "date",
                        ]
                    )

            except (
                ValueError,
                RuntimeError,
                np.linalg.LinAlgError,
            ) as exc:

                record["error"] = str(exc)

            records.append(record)

    table = pd.DataFrame(records)

    # A candidate must pass every fold.
    valid_equations = []

    for equation in equations:

        candidate = table.loc[
            table["equation"].eq(equation)
        ]

        if (
            len(candidate) == len(folds)
            and candidate["status"].eq("valid").all()
        ):
            valid_equations.append(equation)

    if not valid_equations:

        raise RuntimeError(
            f"No candidate passed all folds: {model_id}\n"
            f"{table.to_string(index=False)}"
        )

    # Compare candidates on identical rows.
    for fold_number in range(
        1,
        len(folds) + 1,
    ):

        common_index = None

        for equation in valid_equations:

            prediction = fold_predictions[
                (fold_number, equation)
            ]

            if common_index is None:
                common_index = prediction.index

            else:
                common_index = (
                    common_index.intersection(
                        prediction.index
                    )
                )

        if len(common_index) < minimum_observations:
            raise RuntimeError(
                "Insufficient common validation support."
            )

        fold_eligible = int(
            table.loc[
                table["fold"].eq(fold_number),
                "eligible_rows",
            ].iloc[0]
        )

        if (
            len(common_index) / fold_eligible
            < minimum_coverage
        ):
            raise RuntimeError(
                "Insufficient common validation coverage."
            )

        for equation in valid_equations:

            prediction = fold_predictions[
                (fold_number, equation)
            ].loc[common_index]

            date_mae = (
                prediction["residual"]
                .abs()
                .groupby(prediction["date"])
                .mean()
            )

            selector = (
                table["fold"].eq(fold_number)
                & table["equation"].eq(equation)
            )

            table.loc[
                selector,
                "date_macro_mae",
            ] = float(date_mae.mean())

            table.loc[
                selector,
                "common_rows",
            ] = len(common_index)

            table.loc[
                selector,
                "scored_dates",
            ] = len(date_mae)

    ranking = []

    for equation in valid_equations:

        rows = table.loc[
            table["equation"].eq(equation)
        ]

        score = np.average(
            rows["date_macro_mae"],
            weights=rows["scored_dates"],
        )

        ranking.append(
            (
                float(score),
                len(EQUATION_TERMS[equation]),
                equation,
            )
        )

    ranking.sort()

    winning_equation = ranking[0][2]

    table["selected_equation"] = (
        table["equation"].eq(
            winning_equation
        )
    )

    model = fit_motor_candidate(
        training_data,
        model_id,
        winning_equation,
        config,
    )

    model.diagnostics[
        "selection_date_macro_mae"
    ] = ranking[0][0]

    model.diagnostics[
        "selection_folds"
    ] = len(folds)

    return model, table


# ============================================================
# 11. Frozen residual calibration
# ============================================================

def calibrate_motor_reference(
    model: MotorReferenceModel,
    calibration_data: pd.DataFrame,
    config: dict,
) -> dict:

    if not calibration_data[
        "partition"
    ].eq("calibration").all():

        raise ValueError(
            "Residual calibration requires "
            "calibration rows only."
        )

    calibration = config.get(
        "calibration",
        {},
    )

    prediction = model.predict(
        calibration_data,
        allow_extrapolation=False,
    )

    residuals = prediction[
        "residual"
    ].dropna().to_numpy(dtype=float)

    minimum_observations = int(
        calibration.get(
            "minimum_observations",
            100,
        )
    )

    result = {
        "model_id": model.model_id,
        "observations": int(
            residuals.size
        ),
        "status": "insufficient_support",
        "center": None,
        "scale": None,
        "scale_method": None,
    }

    if residuals.size < minimum_observations:

        model.calibration = result
        return result

    center = float(
        np.median(residuals)
    )

    scale, method = robust_scale(
        residuals,
        iqr_fallback=calibration.get(
            "iqr_fallback",
            True,
        ),
    )

    result.update({
        "center": center,
        "scale": float(scale),
        "scale_method": method,
    })

    if scale <= 0:

        result["status"] = "zero_scale"

        model.calibration = result
        return result

    standardized = (
        residuals - center
    ) / scale

    result["status"] = "calibrated"

    for quantile in calibration.get(
        "diagnostic_quantiles",
        [0.95, 0.99, 0.999],
    ):

        label = f"{quantile:g}"

        result[
            f"absolute_z_quantile_{label}"
        ] = float(
            np.quantile(
                np.abs(standardized),
                quantile,
            )
        )

    model.calibration = result

    return result


# ============================================================
# 12. Partition evaluation
# ============================================================

def evaluate_motor_reference(
    model: MotorReferenceModel,
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    prediction = model.predict(
        data,
        allow_extrapolation=False,
    )

    records = []

    for partition in (
        "train",
        "calibration",
        "evaluation",
    ):

        mask = data["partition"].eq(
            partition
        )

        subset = prediction.loc[mask]

        metrics = regression_metrics(
            subset["observed"],
            subset["expected"],
        )

        date_mae = (
            subset["residual"]
            .abs()
            .groupby(
                data.loc[mask, "date"]
            )
            .mean()
            .dropna()
        )

        z = subset[
            "standardized_residual"
        ].dropna()

        metrics.update({
            "model_id": model.model_id,
            "equation": model.equation,
            "partition": partition,
            "total_rows": len(subset),
            "input_eligible_rows": int(
                subset["input_eligible"].sum()
            ),
            "supported_rows": int(
                subset[
                    "within_training_range"
                ].sum()
            ),
            "outside_training_range_rows": int(
                subset[
                    "outside_training_range"
                ].sum()
            ),
            "residual_coverage_pct": (
                100.0
                * subset[
                    "residual_available"
                ].mean()
            ),
            "date_macro_mae": (
                float(date_mae.mean())
                if len(date_mae)
                else np.nan
            ),
            "scored_dates": len(date_mae),
            "standardized_rows": len(z),
            "median_absolute_z": (
                float(z.abs().median())
                if len(z)
                else np.nan
            ),
        })

        records.append(metrics)

    return prediction, pd.DataFrame(records)


# ============================================================
# 13. Common-support current comparison
# ============================================================

def compare_current_models(
    data: pd.DataFrame,
    prediction_a: pd.DataFrame,
    prediction_b: pd.DataFrame,
) -> pd.DataFrame:

    records = []

    for partition in (
        "train",
        "calibration",
        "evaluation",
    ):

        common = (
            data["partition"].eq(partition)
            & prediction_a["residual_available"]
            & prediction_b["residual_available"]
        )

        contexts = {
            "all_common": common,
            "near_zero_tension": (
                common
                & data["tension"].lt(0.1)
            ),
            "intermediate_tension": (
                common
                & data["tension"].ge(0.1)
                & data["tension"].lt(1.5)
            ),
            "elevated_tension": (
                common
                & data["tension"].ge(1.5)
            ),
        }

        for context, mask in contexts.items():

            observed = data.loc[
                mask,
                "current",
            ]

            metrics_a = regression_metrics(
                observed,
                prediction_a.loc[
                    mask,
                    "expected",
                ],
            )

            metrics_b = regression_metrics(
                observed,
                prediction_b.loc[
                    mask,
                    "expected",
                ],
            )

            mae_a = metrics_a["mae"]
            mae_b = metrics_b["mae"]

            improvement = (
                100.0 * (1.0 - mae_b / mae_a)
                if np.isfinite(mae_a)
                and mae_a > 0
                else np.nan
            )

            records.append({
                "partition": partition,
                "context": context,
                "common_observations": int(
                    mask.sum()
                ),
                "common_dates": int(
                    data.loc[
                        mask,
                        "date",
                    ].nunique()
                ),
                "M3A_mae": mae_a,
                "M3B_mae": mae_b,
                "M3A_rmse": metrics_a["rmse"],
                "M3B_rmse": metrics_b["rmse"],
                "mae_improvement_pct": improvement,
            })

    return pd.DataFrame(records)