
from __future__ import annotations

import inspect
import json
import logging
import os
import time
import uuid

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .motor_features import generate_motor_features
from .conveyor_features import generate_conveyor_features
from .tension_features import generate_tension_features
from .vibration_features import generate_vibration_features
from .environment_features import generate_environment_features
from .actuator_features import generate_actuator_features
from .vision_features import generate_vision_features
from .rolling_features import generate_rolling_features
from .quality_features import generate_quality_features

from .feature_quality import (
    validate_integrated_input,
    validate_integrated_output,
    build_feature_registry,
    generate_feature_statistics,
    generate_group_coverage,
)


LOGGER = logging.getLogger(__name__)


EXECUTION_ORDER = (
    "motor",
    "conveyor",
    "tension",
    "vibration",
    "environment",
    "actuator",
    "vision",
    "rolling",
    "quality",
)


class UniqueKeyLoader(yaml.SafeLoader):
    """YAML loader rejecting duplicate mapping keys."""


def construct_unique_mapping(
    loader,
    node,
    deep=False,
):

    mapping = {}

    for key_node, value_node in node.value:

        key = loader.construct_object(
            key_node,
            deep=deep,
        )

        if key in mapping:
            raise ValueError(
                f"Duplicate YAML key: {key!r}"
            )

        mapping[key] = loader.construct_object(
            value_node,
            deep=deep,
        )

    return mapping


UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    construct_unique_mapping,
)


def load_feature_config(
    path: str | Path,
) -> dict:

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        config = yaml.load(
            file,
            Loader=UniqueKeyLoader,
        )

    if not isinstance(config, dict):
        raise ValueError(
            "Feature configuration must be a mapping."
        )

    required = [
        "storage",
        "features",
        "integration",
        *EXECUTION_ORDER,
    ]

    missing = [
        section for section in required
        if section not in config
    ]

    if missing:
        raise KeyError(
            f"Missing configuration sections: {missing}"
        )

    for section in required:

        if not isinstance(config[section], dict):
            raise TypeError(
                f"Invalid configuration section: "
                f"{section}"
            )

    quality = config["quality"]

    if quality.get("enabled", True):

        required_quality = [
            "sensor_groups",
            "core_groups",
            "required_sensors",
            "optional_groups",
            "minimum_core_coverage",
            "vision",
            "temporal",
            "model_eligibility",
        ]

        missing_quality = [
            key for key in required_quality
            if key not in quality
        ]

        if missing_quality:
            raise KeyError(
                "Incomplete Part 4.9 quality "
                f"configuration: {missing_quality}"
            )

    configured_order = config["integration"].get(
        "execution_order",
        list(EXECUTION_ORDER),
    )

    if tuple(configured_order) != EXECUTION_ORDER:
        raise ValueError(
            "Unsupported integration execution order."
        )

    return config


def write_json(
    data: dict,
    path: Path,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=2,
            allow_nan=False,
        )


def atomic_write_parquet(
    df: pd.DataFrame,
    destination: Path,
    compression: str = "snappy",
) -> None:

    destination = Path(destination)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = destination.with_name(
        f".{destination.stem}."
        f"{uuid.uuid4().hex}.tmp.parquet"
    )

    try:

        df.to_parquet(
            temporary,
            engine="pyarrow",
            compression=compression,
            index=False,
        )

        os.replace(
            temporary,
            destination,
        )

    finally:

        if temporary.exists():
            temporary.unlink()


class FeaturePipeline:

    def __init__(
        self,
        config_path: str | Path,
        mode: str | None = None,
    ):

        self.config_path = (
            Path(config_path).resolve()
        )

        self.root = self.config_path.parent.parent

        self.config = load_feature_config(
            self.config_path
        )

        self.mode = (
            mode
            or self.config["integration"].get(
                "default_mode",
                self.config["features"].get(
                    "mode",
                    "causal",
                ),
            )
        )

        if self.mode not in {
            "causal",
            "offline",
        }:
            raise ValueError(
                f"Unsupported feature mode: {self.mode}"
            )

        features = self.config["features"]

        self.timestamp_column = features.get(
            "timestamp_column",
            "timestamp",
        )

        self.segment_column = features.get(
            "segment_column",
            "segment_id",
        )

        self.date_column = features.get(
            "date_column",
            "acquisition_date",
        )

        self.availability_timestamp_column = (
            features.get(
                "availability_timestamp_column",
                "data_available_timestamp",
            )
        )

        self.sampling_interval_seconds = float(
            features.get(
                "sampling_interval_seconds",
                1.0,
            )
        )

        if not np.isclose(
            self.sampling_interval_seconds,
            1.0,
            rtol=0.0,
            atol=1e-6,
        ):
            raise ValueError(
                "Current integration is configured "
                "for the validated one-second grid."
            )

        storage = self.config["storage"]

        self.input_path = self.resolve_path(
            storage["input_file"]
        )

        output_directory = self.resolve_path(
            storage["output_directory"]
        )

        filename_key = (
            f"{self.mode}_output_filename"
        )

        self.output_path = (
            output_directory
            / storage[filename_key]
        )

        self.report_directory = (
            self.resolve_path(
                storage["report_directory"]
            )
            / "integrated"
            / self.mode
        )

        if self.input_path == self.output_path:
            raise ValueError(
                "Output must not overwrite input."
            )

        self.module_columns = {}
        self.module_reports = []

    def resolve_path(
        self,
        path: str | Path,
    ) -> Path:

        path = Path(path)

        if path.is_absolute():
            return path.resolve()

        return (self.root / path).resolve()

    def common_arguments(self) -> dict:

        return {
            "mode": self.mode,
            "timestamp_column": (
                self.timestamp_column
            ),
            "segment_column": (
                self.segment_column
            ),
            "sampling_interval_seconds": (
                self.sampling_interval_seconds
            ),
        }

    def invoke_generator(
        self,
        generator,
        df: pd.DataFrame,
        arguments: dict,
    ) -> pd.DataFrame:

        signature = inspect.signature(generator)

        unsupported = [
            key for key in arguments
            if key not in signature.parameters
        ]

        if unsupported:
            raise TypeError(
                f"{generator.__name__} does not accept "
                f"arguments {unsupported}. "
                "Check the installed module version."
            )

        result = generator(
            df,
            **arguments,
        )

        if not isinstance(result, pd.DataFrame):
            raise TypeError(
                f"{generator.__name__} must return "
                "a pandas DataFrame."
            )

        return result

    def module_arguments(
        self,
        module: str,
    ) -> dict:

        config = self.config[module]

        common = self.common_arguments()

        if module == "motor":

            common.update({
                "speed_column": config.get(
                    "speed_column",
                    "motor_speed_rpm",
                ),
                "voltage_column": config.get(
                    "voltage_column",
                    "motor_voltage_v",
                ),
                "current_column": config.get(
                    "current_column",
                    "motor_current_a",
                ),
                "frequency_column": config.get(
                    "frequency_column",
                    "motor_frequency_hz",
                ),
                "stopped_threshold_rpm": config.get(
                    "stopped_threshold_rpm",
                    5.0,
                ),
                "minimum_frequency_hz": config.get(
                    "minimum_frequency_hz",
                    0.5,
                ),
            })

        elif module == "conveyor":

            common.update({
                "motor_speed_column": config.get(
                    "motor_speed_column",
                    "motor_speed_rpm",
                ),
                "encoder_speed_column": config.get(
                    "encoder_speed_column",
                    "encoder_rpm",
                ),
                "minimum_motor_speed_rpm": config.get(
                    "minimum_motor_speed_rpm",
                    5.0,
                ),
                "minimum_encoder_speed_rpm": config.get(
                    "minimum_encoder_speed_rpm",
                    5.0,
                ),
                "transmission_ratio": config.get(
                    "transmission_ratio"
                ),
                "pulley_diameter_m": config.get(
                    "pulley_diameter_m"
                ),
                "transmission_direction_sign": (
                    config.get(
                        "transmission_direction_sign",
                        1,
                    )
                ),
            })

        elif module == "tension":

            common.update({
                "tension_column": config.get(
                    "tension_column",
                    "belt_tension_n",
                ),
                "near_zero_threshold_n": config.get(
                    "near_zero_threshold_n",
                    0.1,
                ),
                "elevated_threshold_n": config.get(
                    "elevated_threshold_n",
                    1.5,
                ),
                "reference_tension_n": config.get(
                    "reference_tension_n"
                ),
            })

        elif module == "vibration":

            common.update({
                "fatigue_column": config.get(
                    "fatigue_column",
                    "vibration_fatigue_m_s",
                ),
                "impact_column": config.get(
                    "impact_column",
                    "vibration_impact_m_s2",
                ),
                "fatigue_log_scale_m_s": config.get(
                    "fatigue_log_scale_m_s",
                    0.001,
                ),
                "impact_log_scale_m_s2": config.get(
                    "impact_log_scale_m_s2",
                    1.0,
                ),
            })

        elif module == "environment":

            defaults = {
                "internal_temperature_column":
                    "temperature_internal_c",

                "external_temperature_column":
                    "temperature_external_c",

                "vibration_temperature_column":
                    "temperature_vibration_sensor_c",

                "internal_humidity_column":
                    "humidity_internal_pct",

                "external_humidity_column":
                    "humidity_external_pct",

                "minimum_psychrometric_temperature_c":
                    0.0,

                "maximum_psychrometric_temperature_c":
                    50.0,
            }

            common.update({
                key: config.get(key, value)
                for key, value in defaults.items()
            })

        elif module == "actuator":

            defaults = {
                "position_column":
                    "actuator_position_mm",

                "force_column":
                    "actuator_force_n",

                "tension_column":
                    "belt_tension_n",

                "reference_position_mm":
                    None,

                "minimum_displacement_mm":
                    0.01,

                "motion_threshold_mm_s":
                    0.01,

                "allow_missing_actuator":
                    True,
            }

            common.update({
                key: config.get(key, value)
                for key, value in defaults.items()
            })

        elif module == "vision":

            common.update({
                "ambiguous_product_classes": tuple(
                    config.get(
                        "ambiguous_product_classes",
                        ["whitebox"],
                    )
                ),
                "distance_tolerance_mm": config.get(
                    "distance_tolerance_mm",
                    1e-6,
                ),
            })

        elif module == "rolling":

            defaults = {
                "window_seconds":
                    [10, 30, 60, 300],

                "minimum_coverage_fraction":
                    0.80,

                "signal_statistics":
                    None,

                "correlation_pairs":
                    None,

                "calculate_cross_sensor_correlations":
                    True,

                "minimum_positive_vision_observations":
                    3,

                "minimum_positive_distance_coverage":
                    0.80,

                "minimum_motor_speed_rpm":
                    5.0,

                "minimum_encoder_speed_rpm":
                    5.0,

                "include_vision":
                    True,
            }

            common.update({
                key: config.get(key, value)
                for key, value in defaults.items()
            })

            common["window_seconds"] = tuple(
                common["window_seconds"]
            )

        elif module == "quality":

            vision = config["vision"]

            temporal = config["temporal"]

            eligibility = config["model_eligibility"]

            common.update({
                "sensor_groups":
                    config["sensor_groups"],

                "core_groups":
                    tuple(config["core_groups"]),

                "required_sensors":
                    tuple(config["required_sensors"]),

                "optional_groups":
                    config["optional_groups"],

                "minimum_core_coverage":
                    config["minimum_core_coverage"],

                "window_seconds":
                    tuple(temporal["window_seconds"]),

                "vision_enabled":
                    vision.get("enabled", True),

                "vision_availability_column":
                    vision.get(
                        "availability_column",
                        "vision_available",
                    ),

                "vision_detection_count_column":
                    vision.get(
                        "detection_count_column",
                        "vision_detection_count",
                    ),

                "require_vision":
                    eligibility.get(
                        "require_vision",
                        False,
                    ),

                "require_complete_temporal_window":
                    eligibility.get(
                        "require_complete_temporal_window",
                        False,
                    ),

                "required_temporal_window_seconds":
                    eligibility.get(
                        "required_temporal_window_seconds",
                        60,
                    ),
            })

        else:
            raise ValueError(
                f"Unknown feature module: {module}"
            )

        return common

    def run_module(
        self,
        df: pd.DataFrame,
        module: str,
        generator,
    ) -> pd.DataFrame:

        config = self.config[module]

        if not config.get("enabled", True):

            self.module_columns[module] = []

            self.module_reports.append({
                "module": module,
                "status": "disabled",
                "generated_columns": 0,
                "execution_seconds": 0.0,
            })

            return df

        start = time.perf_counter()

        original_columns = list(df.columns)

        arguments = self.module_arguments(module)

        LOGGER.info(
            "Running module: %s",
            module,
        )

        result = self.invoke_generator(
            generator,
            df,
            arguments,
        )

        integrity = validate_integrated_output(
            df,
            result,
            segment_column=self.segment_column,
            mode=self.mode,
        )

        original_set = set(original_columns)

        new_columns = [
            column for column in result.columns
            if column not in original_set
        ]

        if not new_columns:
            raise RuntimeError(
                f"Enabled module {module} "
                "generated no new columns."
            )

        self.module_columns[module] = new_columns

        elapsed = time.perf_counter() - start

        self.module_reports.append({
            "module": module,
            "status": "completed",
            "input_rows": int(len(df)),
            "output_rows": int(len(result)),
            "input_columns": len(original_columns),
            "output_columns": int(
                len(result.columns)
            ),
            "generated_columns": len(new_columns),
            "execution_seconds": float(elapsed),
            "integrity_passed": (
                integrity["integrity_passed"]
            ),
        })

        LOGGER.info(
            "%s completed: +%d columns in %.2f s",
            module,
            len(new_columns),
            elapsed,
        )

        return result

    def generate_reports(
        self,
        df: pd.DataFrame,
        original_columns: list[str],
    ) -> pd.DataFrame:

        self.report_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        integration = self.config["integration"]

        registry = build_feature_registry(
            df,
            original_columns=original_columns,
            module_columns=self.module_columns,
            mode=self.mode,
            policy=integration.get(
                "feature_registry",
                {},
            ),
        )

        registry.to_csv(
            self.report_directory
            / "feature_registry.csv",
            index=False,
        )

        candidates = registry.loc[
            registry["candidate_predictor"],
            "column",
        ].tolist()

        manifest = {
            "mode": self.mode,
            "candidate_predictor_count": len(
                candidates
            ),
            "candidate_predictors": candidates,
            "final_feature_selection_completed": False,
            "selection_scope": (
                "structural_policy_only"
            ),
            "training_partition_required": True,
            "scaling_applied": False,
        }

        write_json(
            manifest,
            self.report_directory
            / "predictor_manifest.json",
        )

        pd.DataFrame(
            self.module_reports
        ).to_csv(
            self.report_directory
            / "module_execution_summary.csv",
            index=False,
        )

        role_summary = (
            registry.groupby(
                ["module", "role"],
                dropna=False,
            )
            .agg(
                columns=("column", "size"),
                candidate_predictors=(
                    "candidate_predictor",
                    "sum",
                ),
                mean_coverage_pct=(
                    "coverage_pct",
                    "mean",
                ),
            )
            .reset_index()
        )

        role_summary.to_csv(
            self.report_directory
            / "feature_role_summary.csv",
            index=False,
        )

        reporting = integration.get(
            "reporting",
            {},
        )

        if reporting.get(
            "generate_feature_statistics",
            True,
        ):

            statistics = (
                generate_feature_statistics(
                    df,
                    registry,
                )
            )

            statistics.to_csv(
                self.report_directory
                / "integrated_feature_statistics.csv",
                index=False,
            )

        if candidates:

            if reporting.get(
                "generate_segment_summary",
                True,
            ):

                generate_group_coverage(
                    df,
                    candidates,
                    self.segment_column,
                ).to_csv(
                    self.report_directory
                    / "segment_feature_coverage.csv",
                    index=False,
                )

            if reporting.get(
                "generate_daily_summary",
                True,
            ):

                generate_group_coverage(
                    df,
                    candidates,
                    self.date_column,
                ).to_csv(
                    self.report_directory
                    / "daily_feature_coverage.csv",
                    index=False,
                )

        return registry

    def run(self) -> dict[str, Any]:

        start = time.perf_counter()

        self.module_columns = {}
        self.module_reports = []

        if not self.input_path.is_file():
            raise FileNotFoundError(
                f"Preprocessed dataset not found: "
                f"{self.input_path}"
            )

        output_config = self.config[
            "integration"
        ].get("output", {})

        if (
            self.output_path.exists()
            and not output_config.get(
                "overwrite_existing",
                True,
            )
        ):
            raise FileExistsError(
                self.output_path
            )

        LOGGER.info(
            "Loading %s",
            self.input_path,
        )

        original = pd.read_parquet(
            self.input_path
        ).reset_index(drop=True)

        input_validation = (
            validate_integrated_input(
                original,
                timestamp_column=(
                    self.timestamp_column
                ),
                segment_column=(
                    self.segment_column
                ),
                availability_timestamp_column=(
                    self.availability_timestamp_column
                ),
                sampling_interval_seconds=(
                    self.sampling_interval_seconds
                ),
            )
        )

        original_columns = list(
            original.columns
        )

        generators = {
            "motor":
                generate_motor_features,

            "conveyor":
                generate_conveyor_features,

            "tension":
                generate_tension_features,

            "vibration":
                generate_vibration_features,

            "environment":
                generate_environment_features,

            "actuator":
                generate_actuator_features,

            "vision":
                generate_vision_features,

            "rolling":
                generate_rolling_features,

            "quality":
                generate_quality_features,
        }

        featured = original

        for module in EXECUTION_ORDER:

            featured = self.run_module(
                featured,
                module,
                generators[module],
            )

        output_validation = (
            validate_integrated_output(
                original,
                featured,
                segment_column=(
                    self.segment_column
                ),
                mode=self.mode,
            )
        )

        registry = self.generate_reports(
            featured,
            original_columns,
        )

        candidate_count = int(
            registry["candidate_predictor"].sum()
        )

        atomic_write_parquet(
            featured,
            self.output_path,
            compression=output_config.get(
                "compression",
                "snappy",
            ),
        )

        report = {
            "status": "completed",
            "mode": self.mode,
            "input_file": str(self.input_path),
            "output_file": str(self.output_path),
            "report_directory": str(
                self.report_directory
            ),
            "input_rows": int(len(original)),
            "output_rows": int(len(featured)),
            "input_columns": int(
                len(original.columns)
            ),
            "output_columns": int(
                len(featured.columns)
            ),
            "generated_columns": int(
                len(featured.columns)
                - len(original.columns)
            ),
            "segments": int(
                featured[
                    self.segment_column
                ].nunique()
            ),
            "acquisition_dates": int(
                featured[
                    self.date_column
                ].nunique()
            ),
            "candidate_predictor_count": (
                candidate_count
            ),
            "completed_modules": [
                item["module"]
                for item in self.module_reports
                if item["status"] == "completed"
            ],
            "disabled_modules": [
                item["module"]
                for item in self.module_reports
                if item["status"] == "disabled"
            ],
            "input_validation": input_validation,
            "output_validation": output_validation,
            "module_reports": self.module_reports,
            "output_size_mb": float(
                self.output_path.stat().st_size
                / (1024 ** 2)
            ),
            "dataframe_memory_mb": float(
                featured.memory_usage(
                    index=True,
                    deep=True,
                ).sum()
                / (1024 ** 2)
            ),
            "scaling_applied": False,
            "reference_models_fitted": False,
            "failure_labels_generated": False,
            "synthetic_observations_generated": False,
            "dataset_split_performed": False,
            "final_feature_selection_completed": False,
            "execution_seconds": float(
                time.perf_counter() - start
            ),
        }

        write_json(
            report,
            self.report_directory
            / "feature_pipeline_execution_report.json",
        )

        write_json(
            output_validation,
            self.report_directory
            / "feature_integrity_report.json",
        )

        LOGGER.info(
            "Feature dataset saved: %s",
            self.output_path,
        )

        return report