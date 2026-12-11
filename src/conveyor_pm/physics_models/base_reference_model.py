
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .physics_utils import (
    require_columns,
    finite_numeric,
    complete_case_mask,
    fit_constrained_reference,
    calculate_regression_metrics,
)

from .reference_split import (
    require_training_partition,
    PARTITION_COLUMN,
)


@dataclass(frozen=True)
class ParameterSpecification:

    name: str

    initial_value: float

    lower_bound: float

    upper_bound: float

    unit: str

    description: str = ""


class BaseReferenceModel(ABC):

    def __init__(
        self,
        model_name: str,
        input_columns,
        target_column: str,
        parameter_specs,
        minimum_observations: int = 100,
        huber_delta: float = 1.345,
        residual_scale: float | None = None,
        measurement_resolution_scale: float | None = None,
        maximum_function_evaluations: int = 5000,
        require_full_rank: bool = True,
    ):

        self.model_name = str(model_name)

        self.input_columns = tuple(
            input_columns
        )

        self.target_column = str(
            target_column
        )

        self.parameter_specs = tuple(
            parameter_specs
        )

        if not self.model_name.strip():
            raise ValueError(
                "Model name cannot be empty."
            )

        if not self.input_columns:
            raise ValueError(
                "Model inputs cannot be empty."
            )

        if len(set(self.input_columns)) != len(
            self.input_columns
        ):

            raise ValueError(
                "Duplicate model inputs."
            )

        if self.target_column in self.input_columns:

            raise ValueError(
                "Contemporaneous target cannot "
                "also be a model input."
            )

        if not self.parameter_specs:
            raise ValueError(
                "Parameter specifications required."
            )

        names = [
            spec.name
            for spec in self.parameter_specs
        ]

        if len(set(names)) != len(names):

            raise ValueError(
                "Duplicate parameter names."
            )

        for spec in self.parameter_specs:

            if (
                np.isnan(spec.lower_bound)
                or np.isnan(spec.upper_bound)
                or spec.lower_bound >= spec.upper_bound
            ):

                raise ValueError(
                    f"Invalid bounds: {spec.name}"
                )

            if (
                not np.isfinite(spec.initial_value)
                or spec.initial_value < spec.lower_bound
                or spec.initial_value > spec.upper_bound
            ):

                raise ValueError(
                    f"Invalid initial value: {spec.name}"
                )

        self.minimum_observations = (
            minimum_observations
        )

        self.huber_delta = huber_delta

        self.residual_scale = residual_scale

        self.measurement_resolution_scale = (
            measurement_resolution_scale
        )

        self.maximum_function_evaluations = (
            maximum_function_evaluations
        )

        self.require_full_rank = require_full_rank

        self.fit_result_ = None

        self.parameters_ = None

        self.fit_provenance_ = None

        self.input_support_ = None

    @property
    def is_fitted(self) -> bool:

        return (
            self.parameters_ is not None
            and self.fit_result_ is not None
        )

    def require_fitted(self) -> None:

        if not self.is_fitted:

            raise RuntimeError(
                f"Reference model {self.model_name} "
                "has not been fitted."
            )

    @abstractmethod
    def reference_function(
        self,
        X: np.ndarray,
        parameters: np.ndarray,
    ) -> np.ndarray:

        """
        Evaluate the subsystem reference equation.

        X columns must follow self.input_columns.
        """

        raise NotImplementedError

    def operating_eligibility(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:

        """
        Subclasses may override this method to
        enforce physically applicable conditions.

        Eligibility must not use future observations
        or the contemporaneous target residual.
        """

        return pd.Series(
            True,
            index=df.index,
            dtype=bool,
        )

    def input_eligibility(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:

        if not df.index.is_unique:
            raise ValueError(
                "Reference input index must be unique."
            )

        complete = complete_case_mask(
            df,
            self.input_columns,
        )

        operating = self.operating_eligibility(
            df
        )

        if not isinstance(
            operating,
            pd.Series,
        ):

            raise TypeError(
                "Operating eligibility must be "
                "a pandas Series."
            )

        if not operating.index.equals(df.index):

            raise ValueError(
                "Operating eligibility index mismatch."
            )

        operating = (
            operating
            .astype("boolean")
            .fillna(False)
            .astype(bool)
        )

        return complete & operating

    def target_eligibility(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:

        require_columns(
            df,
            [self.target_column],
        )

        return finite_numeric(
            df[self.target_column]
        ).notna()

    def fitting_eligibility(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:

        return (
            self.input_eligibility(df)
            & self.target_eligibility(df)
        )

    def design_matrix(
        self,
        df: pd.DataFrame,
    ) -> np.ndarray:

        require_columns(
            df,
            self.input_columns,
        )

        return np.column_stack([
            finite_numeric(
                df[column]
            ).to_numpy(dtype=float)

            for column in self.input_columns
        ])

    def observation_weights(
        self,
        df: pd.DataFrame,
    ) -> np.ndarray:

        """
        Default: uniform observation weights.

        Subclasses may introduce explicitly
        justified training-only weighting.
        """

        return np.ones(
            len(df),
            dtype=float,
        )

    def fit(
        self,
        df: pd.DataFrame,
    ) -> "BaseReferenceModel":

        require_training_partition(df)

        if self.is_fitted:

            raise RuntimeError(
                "Reference model is already fitted. "
                "Create a new instance for refitting."
            )

        require_columns(
            df,
            [
                "timestamp",
                "segment_id",
                "acquisition_date",
                *self.input_columns,
                self.target_column,
            ],
        )

        if df.duplicated(
            ["segment_id", "timestamp"]
        ).any():

            raise ValueError(
                "Duplicate training temporal keys."
            )

        eligible = self.fitting_eligibility(
            df
        )

        selected = df.loc[
            eligible
        ]

        X = self.design_matrix(
            selected
        )

        y = finite_numeric(
            selected[self.target_column]
        ).to_numpy(dtype=float)

        weights = np.asarray(
            self.observation_weights(selected),
            dtype=float,
        )

        if weights.shape != (len(selected),):

            raise ValueError(
                "Invalid observation weight shape."
            )

        initial = [
            spec.initial_value
            for spec in self.parameter_specs
        ]

        lower = [
            spec.lower_bound
            for spec in self.parameter_specs
        ]

        upper = [
            spec.upper_bound
            for spec in self.parameter_specs
        ]

        fit_result = fit_constrained_reference(
            model_function=self.reference_function,

            X=X,
            y=y,

            initial_parameters=initial,

            lower_bounds=lower,

            upper_bounds=upper,

            weights=weights,

            minimum_observations=(
                self.minimum_observations
            ),

            huber_delta=self.huber_delta,

            residual_scale=self.residual_scale,

            measurement_resolution_scale=(
                self.measurement_resolution_scale
            ),

            maximum_function_evaluations=(
                self.maximum_function_evaluations
            ),

            require_full_rank=(
                self.require_full_rank
            ),
        )

        used = selected.loc[
            weights > 0
        ]

        X_used = X[weights > 0]

        timestamps = pd.to_datetime(
            used["timestamp"],
            utc=True,
            errors="raise",
        )

        if timestamps.isna().any():

            raise ValueError(
                "Missing training timestamps."
            )

        input_support = {}

        for index, column in enumerate(
            self.input_columns
        ):

            input_support[column] = {
                "minimum": float(
                    X_used[:, index].min()
                ),

                "maximum": float(
                    X_used[:, index].max()
                ),
            }

        provenance = {
            "model_name": self.model_name,

            "fit_partition": "train",

            "input_rows": int(len(df)),

            "eligible_rows": int(
                eligible.sum()
            ),

            "fitted_rows": int(
                fit_result.observations
            ),

            "excluded_rows": int(
                len(df)
                - fit_result.observations
            ),

            "training_segments": sorted(
                used["segment_id"]
                .astype(str)
                .unique()
                .tolist()
            ),

            "training_dates": sorted(
                used["acquisition_date"]
                .astype(str)
                .unique()
                .tolist()
            ),

            "first_training_timestamp": (
                timestamps.min().isoformat()
            ),

            "last_training_timestamp": (
                timestamps.max().isoformat()
            ),

            "verified_healthy_baseline": False,

            "reference_interpretation": (
                "operational_reference"
            ),
        }

        # Commit model state only after successful
        # optimization and provenance construction.
        self.fit_result_ = fit_result

        self.parameters_ = (
            fit_result.parameters.copy()
        )

        self.parameters_.setflags(
            write=False
        )

        self.input_support_ = input_support

        self.fit_provenance_ = provenance

        return self

    def extrapolation_flag(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:

        self.require_fitted()

        eligible = self.input_eligibility(
            df
        )

        output = pd.Series(
            pd.NA,
            index=df.index,
            dtype="boolean",
        )

        outside = pd.Series(
            False,
            index=df.index,
            dtype=bool,
        )

        for column, support in (
            self.input_support_.items()
        ):

            values = finite_numeric(
                df[column]
            )

            outside |= (
                values.lt(support["minimum"])
                | values.gt(support["maximum"])
            )

        output.loc[eligible] = (
            outside.loc[eligible]
        )

        return output

    def predict(
        self,
        df: pd.DataFrame,
        abstain_on_extrapolation: bool = True,
    ) -> pd.Series:

        self.require_fitted()

        eligible = self.input_eligibility(
            df
        )

        if abstain_on_extrapolation:

            outside = self.extrapolation_flag(
                df
            )

            eligible &= (
                outside.eq(False)
                .fillna(False)
                .astype(bool)
            )

        output = pd.Series(
            np.nan,
            index=df.index,
            dtype=float,
            name=(
                f"phys_{self.model_name}_expected"
            ),
        )

        if not eligible.any():

            return output

        X = self.design_matrix(
            df.loc[eligible]
        )

        prediction = np.asarray(
            self.reference_function(
                X,
                self.parameters_,
            ),
            dtype=float,
        )

        if prediction.shape != (
            int(eligible.sum()),
        ):

            raise ValueError(
                "Reference prediction shape mismatch."
            )

        prediction[
            ~np.isfinite(prediction)
        ] = np.nan

        output.loc[eligible] = prediction

        return output

    def transform(
        self,
        df: pd.DataFrame,
        abstain_on_extrapolation: bool = True,
    ) -> pd.DataFrame:

        self.require_fitted()

        require_columns(
            df,
            [self.target_column],
        )

        prefix = (
            f"phys_{self.model_name}_"
        )

        expected = self.predict(
            df,
            abstain_on_extrapolation=(
                abstain_on_extrapolation
            ),
        )

        observed = finite_numeric(
            df[self.target_column]
        )

        residual = (
            observed - expected
        ).replace(
            [np.inf, -np.inf],
            np.nan,
        )

        features = pd.DataFrame({
            prefix + "expected":
                expected,

            prefix + "residual":
                residual,

            prefix + "absolute_residual":
                residual.abs(),

            prefix + "input_eligible_flag":
                self.input_eligibility(df),

            prefix + "target_available_flag":
                observed.notna(),

            prefix + "prediction_available_flag":
                expected.notna(),

            prefix + "residual_available_flag":
                residual.notna(),

            prefix + "extrapolation_flag":
                self.extrapolation_flag(df),

        }, index=df.index)

        collisions = df.columns.intersection(
            features.columns
        )

        if len(collisions):

            raise ValueError(
                f"Reference feature collisions: "
                f"{list(collisions)}"
            )

        return pd.concat(
            [df, features],
            axis=1,
        )

    def evaluate(
        self,
        df: pd.DataFrame,
        abstain_on_extrapolation: bool = True,
    ) -> dict:

        self.require_fitted()

        require_columns(
            df,
            [
                self.target_column,
                PARTITION_COLUMN,
            ],
        )

        observed = finite_numeric(
            df[self.target_column]
        )

        predicted = self.predict(
            df,
            abstain_on_extrapolation=(
                abstain_on_extrapolation
            ),
        )

        metrics = calculate_regression_metrics(
            observed,
            predicted,
        )

        outside = self.extrapolation_flag(
            df
        )

        metrics.update({
            "model_name": self.model_name,

            "total_rows": int(len(df)),

            "eligible_input_rows": int(
                self.input_eligibility(df).sum()
            ),

            "target_available_rows": int(
                observed.notna().sum()
            ),

            "prediction_available_rows": int(
                predicted.notna().sum()
            ),

            "extrapolation_rows": int(
                outside.fillna(False).sum()
            ),

            "prediction_coverage_pct": (
                float(
                    100.0
                    * predicted.notna().mean()
                )
                if len(df)
                else None
            ),

            "partitions": sorted(
                df[PARTITION_COLUMN]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            ),

            "abstain_on_extrapolation": (
                abstain_on_extrapolation
            ),
        })

        return metrics

    def get_parameter_table(
        self,
    ) -> pd.DataFrame:

        self.require_fitted()

        records = []

        for index, spec in enumerate(
            self.parameter_specs
        ):

            records.append({
                "model": self.model_name,

                "parameter": spec.name,

                "estimated_value": float(
                    self.parameters_[index]
                ),

                "initial_value": (
                    spec.initial_value
                ),

                "lower_bound": (
                    spec.lower_bound
                ),

                "upper_bound": (
                    spec.upper_bound
                ),

                "active_bound": (
                    self.fit_result_
                    .active_bounds[index]
                ),

                "unit": spec.unit,

                "description": spec.description,
            })

        return pd.DataFrame(
            records
        )

    def get_fit_report(self) -> dict:

        self.require_fitted()

        return {
            "model_name": self.model_name,

            "input_columns": list(
                self.input_columns
            ),

            "target_column": self.target_column,

            "parameters": {
                spec.name: float(
                    self.parameters_[index]
                )

                for index, spec
                in enumerate(
                    self.parameter_specs
                )
            },

            "success": (
                self.fit_result_.success
            ),

            "optimizer_message": (
                self.fit_result_.message
            ),

            "function_evaluations": (
                self.fit_result_
                .function_evaluations
            ),

            "objective_cost": (
                self.fit_result_
                .objective_cost
            ),

            "residual_scale": (
                self.fit_result_
                .residual_scale
            ),

            "residual_scale_method": (
                self.fit_result_
                .residual_scale_method
            ),

            "jacobian_diagnostics": (
                self.fit_result_
                .jacobian_diagnostics
            ),

            "training_metrics": (
                self.fit_result_.metrics
            ),

            "input_support": (
                self.input_support_
            ),

            "fit_provenance": (
                self.fit_provenance_
            ),
        }