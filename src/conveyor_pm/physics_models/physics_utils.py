
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from scipy.optimize import least_squares


def require_columns(
    df: pd.DataFrame,
    columns,
) -> None:

    missing = [
        column for column in columns
        if column not in df.columns
    ]

    if missing:
        raise KeyError(
            f"Missing required columns: {missing}"
        )


def finite_numeric(
    series: pd.Series,
) -> pd.Series:

    return (
        pd.to_numeric(
            series,
            errors="coerce",
        )
        .astype(float)
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
    )


def as_float_array(values) -> np.ndarray:

    if isinstance(values, pd.Series):

        return values.to_numpy(
            dtype=np.float64,
            na_value=np.nan,
        )

    return np.asarray(
        values,
        dtype=np.float64,
    )


def rpm_to_rad_s(values):

    return values * (2.0 * np.pi / 60.0)


def rad_s_to_rpm(values):

    return values * (60.0 / (2.0 * np.pi))


def safe_divide(
    numerator,
    denominator,
    minimum_absolute_denominator: float = 1e-12,
) -> np.ndarray:

    if (
        not np.isfinite(
            minimum_absolute_denominator
        )
        or minimum_absolute_denominator <= 0
    ):
        raise ValueError(
            "Denominator threshold must be positive."
        )

    numerator = as_float_array(numerator)
    denominator = as_float_array(denominator)

    if numerator.shape != denominator.shape:
        raise ValueError(
            "Numerator and denominator shapes differ."
        )

    output = np.full(
        numerator.shape,
        np.nan,
        dtype=float,
    )

    eligible = (
        np.isfinite(numerator)
        & np.isfinite(denominator)
        & (
            np.abs(denominator)
            >= minimum_absolute_denominator
        )
    )

    with np.errstate(
        divide="ignore",
        invalid="ignore",
        over="ignore",
    ):

        np.divide(
            numerator,
            denominator,
            out=output,
            where=eligible,
        )

    output[~np.isfinite(output)] = np.nan

    return output


def complete_case_mask(
    df: pd.DataFrame,
    columns,
) -> pd.Series:

    columns = list(columns)

    if not columns:
        raise ValueError(
            "At least one column is required."
        )

    require_columns(df, columns)

    mask = pd.Series(
        True,
        index=df.index,
        dtype=bool,
    )

    for column in columns:

        mask &= finite_numeric(
            df[column]
        ).notna()

    return mask


@dataclass(frozen=True)
class RobustLocationScale:

    location: float
    scale: float

    method: str
    observations: int

    valid: bool


def robust_location_scale(
    values,
    minimum_observations: int = 2,
    measurement_resolution_scale: float | None = None,
) -> RobustLocationScale:

    if minimum_observations < 1:
        raise ValueError(
            "minimum_observations must be positive."
        )

    if measurement_resolution_scale is not None:

        if (
            not np.isfinite(
                measurement_resolution_scale
            )
            or measurement_resolution_scale <= 0
        ):
            raise ValueError(
                "Invalid measurement resolution scale."
            )

    values = as_float_array(values).ravel()

    values = values[
        np.isfinite(values)
    ]

    n = len(values)

    if n < minimum_observations:

        return RobustLocationScale(
            location=np.nan,
            scale=np.nan,
            method="insufficient_observations",
            observations=n,
            valid=False,
        )

    median = float(
        np.median(values)
    )

    mad = float(
        np.median(
            np.abs(values - median)
        )
    )

    mad_scale = 1.4826 * mad

    if np.isfinite(mad_scale) and mad_scale > 0:

        return RobustLocationScale(
            location=median,
            scale=mad_scale,
            method="mad",
            observations=n,
            valid=True,
        )

    q25, q75 = np.quantile(
        values,
        [0.25, 0.75],
    )

    iqr_scale = float(
        (q75 - q25) / 1.349
    )

    if np.isfinite(iqr_scale) and iqr_scale > 0:

        return RobustLocationScale(
            location=median,
            scale=iqr_scale,
            method="iqr",
            observations=n,
            valid=True,
        )

    if measurement_resolution_scale is not None:

        return RobustLocationScale(
            location=median,
            scale=float(
                measurement_resolution_scale
            ),
            method="measurement_resolution",
            observations=n,
            valid=True,
        )

    return RobustLocationScale(
        location=median,
        scale=np.nan,
        method="zero_scale",
        observations=n,
        valid=False,
    )


def huber_loss(
    residuals,
    delta: float = 1.345,
) -> np.ndarray:

    if not np.isfinite(delta) or delta <= 0:
        raise ValueError(
            "Huber delta must be positive."
        )

    residuals = as_float_array(residuals)

    absolute = np.abs(residuals)

    return np.where(
        absolute <= delta,
        0.5 * residuals ** 2,
        delta * (
            absolute - 0.5 * delta
        ),
    )


def calculate_regression_metrics(
    observed,
    predicted,
) -> dict:

    observed = as_float_array(
        observed
    ).ravel()

    predicted = as_float_array(
        predicted
    ).ravel()

    if observed.shape != predicted.shape:
        raise ValueError(
            "Observed and predicted shapes differ."
        )

    eligible = (
        np.isfinite(observed)
        & np.isfinite(predicted)
    )

    y = observed[eligible]
    yhat = predicted[eligible]

    n = len(y)

    if n == 0:

        return {
            "observations": 0,
            "mae": None,
            "rmse": None,
            "median_absolute_error": None,
            "mean_residual": None,
            "median_residual": None,
            "r2": None,
        }

    residual = y - yhat

    sse = float(
        np.sum(residual ** 2)
    )

    sst = float(
        np.sum(
            (y - y.mean()) ** 2
        )
    )

    return {
        "observations": int(n),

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

        "mean_residual": float(
            np.mean(residual)
        ),

        "median_residual": float(
            np.median(residual)
        ),

        "r2": (
            float(1.0 - sse / sst)
            if n > 1 and sst > 0
            else None
        ),
    }


def calculate_jacobian_diagnostics(
    jacobian,
) -> dict:

    jacobian = as_float_array(
        jacobian
    )

    if jacobian.ndim != 2:
        raise ValueError(
            "Jacobian must be two-dimensional."
        )

    if not np.isfinite(jacobian).all():
        raise ValueError(
            "Nonfinite Jacobian."
        )

    n_rows, n_parameters = jacobian.shape

    if n_rows == 0 or n_parameters == 0:
        raise ValueError(
            "Empty Jacobian."
        )

    singular_values = np.linalg.svd(
        jacobian,
        compute_uv=False,
    )

    rank = int(
        np.linalg.matrix_rank(jacobian)
    )

    full_rank = rank == n_parameters

    condition_number = None

    if (
        full_rank
        and singular_values[-1] > 0
    ):

        condition_number = float(
            singular_values[0]
            / singular_values[-1]
        )

    return {
        "observations": int(n_rows),

        "parameters": int(n_parameters),

        "rank": rank,

        "full_column_rank": bool(full_rank),

        "condition_number": condition_number,

        "singular_values": [
            float(value)
            for value in singular_values
        ],
    }


@dataclass(frozen=True)
class ReferenceFitResult:

    parameters: np.ndarray

    success: bool

    message: str

    observations: int

    function_evaluations: int

    residual_scale: float

    residual_scale_method: str

    objective_cost: float

    active_bounds: tuple

    jacobian_diagnostics: dict

    metrics: dict


def fit_constrained_reference(
    model_function: Callable,
    X,
    y,
    initial_parameters,
    lower_bounds,
    upper_bounds,
    weights=None,
    minimum_observations: int = 100,
    huber_delta: float = 1.345,
    residual_scale: float | None = None,
    measurement_resolution_scale: float | None = None,
    maximum_function_evaluations: int = 5000,
    require_full_rank: bool = True,
) -> ReferenceFitResult:

    X = as_float_array(X)

    y = as_float_array(y).ravel()

    initial = as_float_array(
        initial_parameters
    ).ravel()

    lower = as_float_array(
        lower_bounds
    ).ravel()

    upper = as_float_array(
        upper_bounds
    ).ravel()

    if X.ndim != 2:
        raise ValueError(
            "X must be two-dimensional."
        )

    if X.shape[0] != len(y):
        raise ValueError(
            "X and y observation counts differ."
        )

    if not (
        initial.shape
        == lower.shape
        == upper.shape
    ):
        raise ValueError(
            "Parameter and bound shapes differ."
        )

    if len(initial) == 0:
        raise ValueError(
            "No model parameters."
        )

    if not np.isfinite(initial).all():
        raise ValueError(
            "Initial parameters must be finite."
        )

    if np.isnan(lower).any() or np.isnan(upper).any():
        raise ValueError(
            "Parameter bounds contain NaN."
        )

    if np.any(lower >= upper):
        raise ValueError(
            "Lower bounds must be below upper bounds."
        )

    if (
        np.any(initial < lower)
        or np.any(initial > upper)
    ):
        raise ValueError(
            "Initial parameters outside bounds."
        )

    if minimum_observations < 1:
        raise ValueError(
            "Invalid minimum observation count."
        )

    if maximum_function_evaluations < 1:
        raise ValueError(
            "Invalid maximum function evaluations."
        )

    if not np.isfinite(huber_delta) or huber_delta <= 0:
        raise ValueError(
            "Invalid Huber threshold."
        )

    if weights is None:

        weights = np.ones(
            len(y),
            dtype=float,
        )

    else:

        weights = as_float_array(
            weights
        ).ravel()

    if len(weights) != len(y):
        raise ValueError(
            "Invalid observation weight shape."
        )

    if (
        not np.isfinite(weights).all()
        or np.any(weights < 0)
    ):
        raise ValueError(
            "Weights must be finite and nonnegative."
        )

    eligible = (
        np.isfinite(X).all(axis=1)
        & np.isfinite(y)
        & (weights > 0)
    )

    X = X[eligible]
    y = y[eligible]
    weights = weights[eligible]

    required = max(
        minimum_observations,
        len(initial) + 1,
    )

    if len(y) < required:

        raise ValueError(
            "Insufficient eligible observations: "
            f"{len(y)} < {required}"
        )

    # Normalize weights to mean one.
    weights = weights / weights.mean()

    def predict(parameters):

        prediction = as_float_array(
            model_function(
                X,
                parameters,
            )
        )

        if prediction.shape != y.shape:
            raise ValueError(
                "Invalid model prediction shape."
            )

        if not np.isfinite(prediction).all():
            raise ValueError(
                "Model generated nonfinite predictions."
            )

        return prediction

    if residual_scale is None:

        initial_residual = (
            y - predict(initial)
        )

        scale_result = robust_location_scale(
            initial_residual,
            minimum_observations=required,
            measurement_resolution_scale=(
                measurement_resolution_scale
            ),
        )

        if not scale_result.valid:

            raise ValueError(
                "Unable to identify a positive "
                "initial residual scale. "
                f"Reason: {scale_result.method}"
            )

        scale = scale_result.scale

        scale_method = scale_result.method

    else:

        scale = float(residual_scale)

        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(
                "Residual scale must be positive."
            )

        scale_method = "explicit"

    def objective(parameters):

        return (
            y - predict(parameters)
        ) / scale

    # scipy's callable loss uses squared residuals.
    # Applying weights here implements w * Huber(u),
    # rather than Huber(sqrt(w) * u).
    def weighted_huber(z):

        z = np.asarray(
            z,
            dtype=float,
        )

        rho = np.empty(
            (3, len(z)),
            dtype=float,
        )

        threshold_squared = huber_delta ** 2

        quadratic = z <= threshold_squared

        rho[0, quadratic] = z[quadratic]
        rho[1, quadratic] = 1.0
        rho[2, quadratic] = 0.0

        root = np.sqrt(
            z[~quadratic]
        )

        rho[0, ~quadratic] = (
            2.0 * huber_delta * root
            - threshold_squared
        )

        rho[1, ~quadratic] = (
            huber_delta / root
        )

        rho[2, ~quadratic] = (
            -0.5
            * huber_delta
            / root ** 3
        )

        rho *= weights[None, :]

        return rho

    result = least_squares(
        objective,
        x0=initial,
        bounds=(lower, upper),
        loss=weighted_huber,
        f_scale=1.0,
        x_scale="jac",
        max_nfev=maximum_function_evaluations,
    )

    if not result.success:

        raise RuntimeError(
            "Reference optimization failed: "
            f"{result.message}"
        )

    # This is the optimizer's robust-loss-adjusted
    # Jacobian, not an independent physical
    # identifiability proof.
    diagnostics = (
        calculate_jacobian_diagnostics(
            result.jac
        )
    )

    if (
        require_full_rank
        and not diagnostics["full_column_rank"]
    ):

        raise ValueError(
            "Rank-deficient reference model. "
            "Reduce redundant parameters or "
            "improve experimental excitation."
        )

    prediction = predict(result.x)

    return ReferenceFitResult(
        parameters=result.x.copy(),

        success=bool(result.success),

        message=str(result.message),

        observations=int(len(y)),

        function_evaluations=int(
            result.nfev
        ),

        residual_scale=float(scale),

        residual_scale_method=scale_method,

        objective_cost=float(result.cost),

        active_bounds=tuple(
            int(value)
            for value in result.active_mask
        ),

        jacobian_diagnostics=diagnostics,

        metrics=calculate_regression_metrics(
            y,
            prediction,
        ),
    )