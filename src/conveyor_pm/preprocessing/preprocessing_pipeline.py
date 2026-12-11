
"""
Integrated preprocessing pipeline.

PIM_CovRet:
Physics-Informed Predictive Maintenance
of Conveyor Belt Systems.

This pipeline performs offline sensor reconstruction
and deterministic preprocessing.

Fitted statistical models, normalization and
failure labelling are intentionally excluded.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


from .missing_values import (
    process_missing_values
)

from .humidity_imputation import (
    correct_humidity
)

from .temperature_correction import (
    correct_temperature
)

from .tension_correction import (
    correct_tension
)

from .operating_conditions import (
    identify_operating_conditions
)

from .preprocessing_quality import (
    validate_preprocessing_integrity,
    generate_preprocessing_report
)


SENSOR_COLUMNS = [

    "encoder_rpm",

    "motor_speed_rpm",

    "motor_voltage_v",

    "motor_current_a",

    "motor_frequency_hz",

    "temperature_internal_c",

    "temperature_external_c",

    "temperature_vibration_sensor_c",

    "humidity_internal_pct",

    "humidity_external_pct",

    "vibration_fatigue_m_s",

    "vibration_impact_m_s2",

    "belt_tension_n"
]


class PreprocessingPipeline:

    # ==================================================
    # 1. INITIALIZATION
    # ==================================================

    def __init__(self, config_path):

        self.config_path = (
            Path(config_path).resolve()
        )

        self.root = (
            self.config_path.parent.parent
        )

        self.config = self._load_config()

        self.storage = self.config["storage"]

        self.settings = (
            self.config["preprocessing"]
        )

        self.timestamp_column = (
            self.settings.get(
                "timestamp_column",
                "timestamp"
            )
        )

        self.segment_column = (
            self.settings.get(
                "segment_column",
                "segment_id"
            )
        )

        self.date_column = (
            self.settings.get(
                "date_column",
                "acquisition_date"
            )
        )

        self.sampling_interval_seconds = float(
            self.settings.get(
                "sampling_interval_seconds",
                1.0
            )
        )

        self.mode = self.settings.get(
            "mode",
            "offline"
        )

        self.input_path = (

            self.root

            / self.storage["input_file"]
        )

        self.output_directory = (

            self.root

            / self.storage["output_directory"]
        )

        self.output_path = (

            self.output_directory

            / self.storage["output_filename"]
        )

        self.report_directory = (

            self.root

            / self.storage["report_directory"]
        )

        self.stage_records = []

        self._validate_config()

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.report_directory.mkdir(
            parents=True,
            exist_ok=True
        )

    # ==================================================
    # 2. CONFIGURATION
    # ==================================================

    def _load_config(self):

        if not self.config_path.exists():

            raise FileNotFoundError(
                self.config_path
            )

        with self.config_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            config = yaml.safe_load(file)

        if not isinstance(config, dict):

            raise ValueError(
                "Preprocessing configuration "
                "must be a YAML mapping."
            )

        required = [

            "storage",

            "preprocessing",

            "missing_values",

            "humidity",

            "temperature",

            "tension",

            "operating_conditions",

            "quality"
        ]

        missing = [

            key for key in required

            if key not in config
        ]

        if missing:

            raise KeyError(
                f"Missing configuration sections: "
                f"{missing}"
            )

        return config

    def _validate_config(self):

        if self.mode != "offline":

            raise ValueError(
                "This integrated pipeline supports "
                "offline preprocessing only. "
                "Causal preprocessing requires "
                "separate implementation."
            )

        if self.sampling_interval_seconds != 1.0:

            raise ValueError(
                "Existing reconstruction modules "
                "require a one-second grid."
            )

        if self.input_path == self.output_path:

            raise ValueError(
                "Input and output paths must differ."
            )

        tension = self.config["tension"]

        normalization = tension.get(
            "normalization",
            {}
        )

        if normalization.get("enabled", False):

            raise ValueError(
                "Tension normalization must be "
                "performed after model partitioning."
            )

        missing = self.config["missing_values"]

        unsupported = [

            key for key in [

                "cross_segment_interpolation",

                "partial_long_gap_interpolation",

                "interpolate_across_operating_transitions"

            ]

            if missing.get(key, False)
        ]

        if unsupported:

            raise ValueError(
                f"Unsupported interpolation settings: "
                f"{unsupported}"
            )

        if not missing.get(
            "internal_gaps_only", True
        ):

            raise ValueError(
                "Boundary extrapolation is unsupported."
            )

        if missing.get("method", "linear") != "linear":

            raise ValueError(
                "Only linear short-gap reconstruction "
                "is currently supported."
            )

        if self.config["humidity"].get(
            "allow_external_humidity_fallback",
            False
        ):

            raise ValueError(
                "Uncalibrated external humidity "
                "fallback is unsupported."
            )

        if tension.get(
            "replace_nonpositive_measurements",
            False
        ):

            raise ValueError(
                "Nonpositive tension measurements "
                "must not be replaced."
            )

        if tension.get("enabled", True):

            if not tension.get(
                "interpolate_acquisition_gaps", True
            ):

                raise ValueError(
                    "Disable the tension stage instead "
                    "of requesting an unsupported mode."
                )

        operating_interval = float(

            self.config["operating_conditions"].get(

                "sampling_interval_seconds",

                self.sampling_interval_seconds
            )
        )

        if operating_interval != (
            self.sampling_interval_seconds
        ):

            raise ValueError(
                "Operating regime sampling interval "
                "does not match the synchronized grid."
            )

        vibration = self.config.get(
            "vibration", {}
        )

        if any(

            vibration.get(key, False)

            for key in [
                "interpolate",
                "smooth",
                "clip_peaks"
            ]
        ):

            raise ValueError(
                "Vibration modification is unsupported."
            )

        vision = self.config.get(
            "vision", {}
        )

        if (

            vision.get("interpolate", False)

            or vision.get("forward_fill", False)
        ):

            raise ValueError(
                "Vision reconstruction is unsupported."
            )

        generic_columns = set(
            missing.get("columns", [])
        )

        dedicated_columns = {

            "humidity_internal_pct",

            "humidity_external_pct",

            "belt_tension_n",

            "temperature_internal_c",

            "temperature_external_c",

            "temperature_vibration_sensor_c",

            "vibration_fatigue_m_s",

            "vibration_impact_m_s2"
        }

        overlap = (
            generic_columns & dedicated_columns
        )

        if overlap:

            raise ValueError(
                f"Remove dedicated sensor channels "
                f"from missing_values.columns: "
                f"{sorted(overlap)}"
            )

    # ==================================================
    # 3. LOAD SYNCHRONIZED DATA
    # ==================================================

    def load_data(self):

        if not self.input_path.exists():

            raise FileNotFoundError(
                f"Synchronized dataset not found: "
                f"{self.input_path}"
            )

        df = pd.read_parquet(
            self.input_path
        )

        if df.empty:

            raise ValueError(
                "Synchronized dataset is empty."
            )

        required = [

            self.timestamp_column,

            self.segment_column,

            self.date_column,

            "empty_bin_flag",

            "operating_state",

            "vision_available",

            "vision_detection_count",

            "data_available_timestamp"
        ]

        required.extend(
            SENSOR_COLUMNS
        )

        required.extend([

            f"{sensor}_valid"

            for sensor in SENSOR_COLUMNS
        ])

        missing = [

            column for column in required

            if column not in df.columns
        ]

        if missing:

            raise KeyError(
                f"Missing synchronized columns: "
                f"{missing}"
            )

        keys = [

            self.segment_column,

            self.timestamp_column
        ]

        df = df.sort_values(

            keys,

            kind="stable"

        ).reset_index(drop=True)

        validate_preprocessing_integrity(

            original=df,

            processed=df,

            segment_column=self.segment_column,

            timestamp_column=self.timestamp_column,

            sampling_interval_seconds=(
                self.sampling_interval_seconds
            )
        )

        return df

    # ==================================================
    # 4. STAGE EXECUTION
    # ==================================================

    def _execute_stage(
        self,
        name,
        function,
        df
    ):

        print("\n" + "-" * 70)

        print(f"STAGE: {name}")

        start = time.perf_counter()

        original_rows = len(df)

        original_columns = list(
            df.columns
        )

        result = function(df)

        if not isinstance(
            result,
            pd.DataFrame
        ):

            raise TypeError(
                f"{name} must return a DataFrame."
            )

        validate_preprocessing_integrity(

            original=df,

            processed=result,

            segment_column=self.segment_column,

            timestamp_column=self.timestamp_column,

            sampling_interval_seconds=(
                self.sampling_interval_seconds
            )
        )

        elapsed = (
            time.perf_counter() - start
        )

        new_columns = [

            column

            for column in result.columns

            if column not in original_columns
        ]

        record = {

            "stage": name,

            "input_rows": original_rows,

            "output_rows": len(result),

            "input_columns": len(
                original_columns
            ),

            "output_columns": len(
                result.columns
            ),

            "new_column_count": len(
                new_columns
            ),

            "new_columns": new_columns,

            "elapsed_seconds": elapsed,

            "status": "completed"
        }

        self.stage_records.append(
            record
        )

        print(f"Rows: {len(result):,}")

        print(
            f"New columns: {len(new_columns)}"
        )

        print(
            f"Execution time: {elapsed:.2f} s"
        )

        return result

    # ==================================================
    # 5. GENERIC SHORT-GAP RECONSTRUCTION
    # ==================================================

    def _process_missing_values(self, df):

        settings = self.config[
            "missing_values"
        ]

        return process_missing_values(

            df,

            columns=settings["columns"],

            maximum_gap_bins=settings.get(
                "maximum_gap_bins",
                2
            ),

            segment_column=self.segment_column,

            timestamp_column=self.timestamp_column,

            prevent_state_transitions=True
        )

    # ==================================================
    # 6. HUMIDITY CORRECTION
    # ==================================================

    def _process_humidity(self, df):

        settings = self.config["humidity"]

        result, daily_reference = (
            correct_humidity(

                df,

                mode=self.mode,

                minimum_observations=settings.get(
                    "minimum_reference_observations",
                    60
                ),

                maximum_iqr=settings.get(
                    "maximum_daily_iqr_pct",
                    2.0
                ),

                date_column=self.date_column,

                segment_column=self.segment_column,

                timestamp_column=self.timestamp_column
            )
        )

        daily_reference.to_csv(

            self.report_directory

            / "humidity_daily_reference.csv",

            index=False
        )

        # Only reconstruct external humidity here
        # if the dedicated humidity module has not
        # already produced its corrected values.

        external = settings.get(

            "external_column",

            "humidity_external_pct"
        )

        if f"{external}_corrected" not in result.columns:

            result = process_missing_values(

                result,

                columns=[external],

                maximum_gap_bins=self.config[
                    "missing_values"
                ].get(
                    "maximum_gap_bins", 2
                ),

                segment_column=self.segment_column,

                timestamp_column=self.timestamp_column,

                prevent_state_transitions=True
            )

        return result

    # ==================================================
    # 7. TEMPERATURE CORRECTION
    # ==================================================

    def _process_temperature(self, df):

        settings = self.config[
            "temperature"
        ]

        return correct_temperature(

            df,

            columns=settings["columns"],

            maximum_gap_bins=settings.get(
                "maximum_gap_bins",
                2
            ),

            segment_column=self.segment_column,

            timestamp_column=self.timestamp_column,

            zero_is_suspect=settings.get(
                "zero_is_suspect",
                True
            )
        )

    # ==================================================
    # 8. BELT TENSION CORRECTION
    # ==================================================

    def _process_tension(self, df):

        settings = self.config["tension"]

        return correct_tension(

            df,

            maximum_gap_bins=settings.get(
                "maximum_gap_bins",
                2
            ),

            segment_column=self.segment_column,

            timestamp_column=self.timestamp_column,

            near_zero_threshold_n=settings.get(
                "near_zero_threshold_n",
                0.1
            ),

            elevated_threshold_n=settings.get(
                "elevated_threshold_n",
                1.5
            ),

            reference_value_n=None
        )

    # ==================================================
    # 9. OPERATING REGIME IDENTIFICATION
    # ==================================================

    def _process_operating_conditions(self, df):

        settings = self.config[
            "operating_conditions"
        ]

        motor_column = settings.get(

            "motor_speed_column",

            "motor_speed_rpm_corrected"
        )

        encoder_column = settings.get(

            "encoder_speed_column",

            "encoder_rpm_corrected"
        )

        if motor_column not in df.columns:

            motor_column = "motor_speed_rpm_valid"

        if encoder_column not in df.columns:

            encoder_column = "encoder_rpm_valid"

        return identify_operating_conditions(

            df,

            motor_speed_column=motor_column,

            encoder_speed_column=encoder_column,

            sampling_interval_seconds=(
                self.sampling_interval_seconds
            ),

            stopped_threshold_rpm=settings.get(
                "stopped_threshold_rpm",
                5.0
            ),

            acceleration_threshold_rpm_s=settings.get(
                "acceleration_threshold_rpm_s",
                10.0
            ),

            deceleration_threshold_rpm_s=settings.get(
                "deceleration_threshold_rpm_s",
                -10.0
            ),

            startup_duration_seconds=settings.get(
                "startup_duration_seconds",
                5.0
            ),

            allow_imputed_speed=settings.get(
                "allow_imputed_speed",
                False
            )
        )

    # ==================================================
    # 10. SENSOR PROVENANCE
    # ==================================================

    def _add_sensor_provenance(self, df):

        result = df.copy()

        reconstructed_flags = []

        for sensor in SENSOR_COLUMNS:

            valid_column = f"{sensor}_valid"

            corrected_column = (
                f"{sensor}_corrected"
            )

            flag_column = (
                f"{sensor}_imputed_flag"
            )

            if corrected_column not in result.columns:

                result[corrected_column] = (
                    result[valid_column]
                )

            if flag_column not in result.columns:

                reconstructed = (

                    result[valid_column].isna()

                    & result[corrected_column].notna()
                )

                if reconstructed.any():

                    raise RuntimeError(
                        f"{sensor}: reconstructed "
                        f"values lack imputation flags."
                    )

                result[flag_column] = False

            measured = (
                result[valid_column].notna()
            )

            imputed = (

                result[flag_column]

                .fillna(False)

                .astype(bool)
            )

            available = (
                result[corrected_column].notna()
            )

            status = np.select(

                [

                    imputed & available,

                    measured & available
                ],

                [

                    "reconstructed",

                    "measured"
                ],

                default="unavailable"
            )

            result[f"{sensor}_value_status"] = (
                pd.Categorical(

                    status,

                    categories=[

                        "measured",

                        "reconstructed",

                        "unavailable"
                    ]
                )
            )

            reconstructed_flags.append(
                flag_column
            )

        result["reconstructed_sensor_count"] = (

            result[reconstructed_flags]

            .fillna(False)

            .astype(bool)

            .sum(axis=1)

            .astype("int16")
        )

        result["any_sensor_reconstructed_flag"] = (

            result["reconstructed_sensor_count"]

            .gt(0)
        )

        result["measured_sensor_count"] = (

            result[

                [

                    f"{sensor}_valid"

                    for sensor in SENSOR_COLUMNS
                ]
            ]

            .notna()

            .sum(axis=1)

            .astype("int16")
        )

        result["available_sensor_count"] = (

            result[

                [

                    f"{sensor}_corrected"

                    for sensor in SENSOR_COLUMNS
                ]
            ]

            .notna()

            .sum(axis=1)

            .astype("int16")
        )

        result["unavailable_sensor_count"] = (

            len(SENSOR_COLUMNS)

            - result["available_sensor_count"]
        ).astype("int16")

        result["sensor_availability_fraction"] = (

            result["available_sensor_count"]

            / len(SENSOR_COLUMNS)
        )

        # Conservative offline availability marker:
        # reconstructed rows must not be treated as
        # immediately available online measurements.

        result["preprocessing_mode"] = (
            self.mode
        )

        result["offline_reconstruction_flag"] = (

            result["any_sensor_reconstructed_flag"]
        )

        return result

    # ==================================================
    # 11. SAVE EXECUTION REPORTS
    # ==================================================

    def _save_execution_report(
        self,
        report
    ):

        execution_path = (

            self.report_directory

            / "preprocessing_execution_report.json"
        )

        with execution_path.open(

            "w",

            encoding="utf-8"

        ) as file:

            json.dump(

                report,

                file,

                indent=4,

                allow_nan=False
            )

        stage_table = pd.DataFrame(
            self.stage_records
        )

        if "new_columns" in stage_table.columns:

            stage_table["new_columns"] = (

                stage_table["new_columns"]

                .apply(
                    lambda columns:
                    ";".join(columns)
                )
            )

        stage_table.to_csv(

            self.report_directory

            / "preprocessing_stage_summary.csv",

            index=False
        )

    # ==================================================
    # 12. COMPLETE PIPELINE
    # ==================================================

    def run(self):

        self.stage_records = []

        pipeline_start = time.perf_counter()

        print("=" * 70)

        print(
            "PIM_CovRet PREPROCESSING PIPELINE"
        )

        print("=" * 70)

        print(f"Mode: {self.mode}")

        print(f"Input: {self.input_path}")

        original = self.load_data()

        df = original.copy(deep=True)

        print(
            f"\nInput rows: {len(df):,}"
        )

        print(
            f"Input columns: {len(df.columns)}"
        )

        print(

            "Acquisition segments: "

            f"{df[self.segment_column].nunique()}"
        )

        stages = [

            (

                "Short-gap reconstruction",

                "missing_values",

                self._process_missing_values
            ),

            (

                "Humidity correction",

                "humidity",

                self._process_humidity
            ),

            (

                "Temperature correction",

                "temperature",

                self._process_temperature
            ),

            (

                "Belt tension correction",

                "tension",

                self._process_tension
            ),

            (

                "Operating regime identification",

                "operating_conditions",

                self._process_operating_conditions
            )
        ]

        for name, config_key, function in stages:

            enabled = self.config[
                config_key
            ].get(
                "enabled",
                True
            )

            if enabled:

                df = self._execute_stage(

                    name,

                    function,

                    df
                )

            else:

                print(
                    f"\nSkipping disabled stage: "
                    f"{name}"
                )

        df = self._execute_stage(

            "Sensor provenance generation",

            self._add_sensor_provenance,

            df
        )

        # ==============================================
        # FINAL QUALITY VERIFICATION
        # ==============================================

        print("\n" + "-" * 70)

        print(
            "FINAL PREPROCESSING QUALITY VERIFICATION"
        )

        quality_report = (
            generate_preprocessing_report(

                original=original,

                processed=df,

                sensor_columns=SENSOR_COLUMNS,

                report_directory=(
                    self.report_directory
                ),

                segment_column=self.segment_column,

                timestamp_column=self.timestamp_column,

                sampling_interval_seconds=(
                    self.sampling_interval_seconds
                ),

                strict=True
            )
        )

        if not quality_report[
            "quality_checks_passed"
        ]:

            raise RuntimeError(
                "Preprocessing quality verification "
                "failed. Dataset will not be saved."
            )

        # ==============================================
        # SAVE VERIFIED DATASET
        # ==============================================

        temporary_path = (
            self.output_path.with_suffix(
                ".tmp.parquet"
            )
        )

        try:

            df.to_parquet(

                temporary_path,

                index=False,

                compression="snappy"
            )

            temporary_path.replace(
                self.output_path
            )

        finally:

            if temporary_path.exists():

                temporary_path.unlink()

        elapsed = (

            time.perf_counter()

            - pipeline_start
        )

        execution_report = {

            "project": "PIM_CovRet",

            "preprocessing_mode": self.mode,

            "input_file": str(
                self.input_path
            ),

            "output_file": str(
                self.output_path
            ),

            "input_rows": len(original),

            "output_rows": len(df),

            "input_columns": len(
                original.columns
            ),

            "output_columns": len(
                df.columns
            ),

            "acquisition_segments": int(

                df[self.segment_column]

                .nunique()
            ),

            "sensor_channels": len(
                SENSOR_COLUMNS
            ),

            "reconstructed_sensor_values": int(

                df["reconstructed_sensor_count"]

                .sum()
            ),

            "rows_with_reconstructed_values": int(

                df["any_sensor_reconstructed_flag"]

                .sum()
            ),

            "mean_sensor_availability_pct": float(

                100

                * df["sensor_availability_fraction"]

                .mean()
            ),

            "quality_checks_passed": True,

            "outlier_detector_fitted": False,

            "normalization_applied": False,

            "failure_labels_generated": False,

            "online_ready": False,

            "execution_time_seconds": elapsed,

            "stages": self.stage_records,

            "quality_report": quality_report
        }

        self._save_execution_report(
            execution_report
        )

        print("\n" + "=" * 70)

        print(
            "PREPROCESSING COMPLETED SUCCESSFULLY"
        )

        print("=" * 70)

        print(
            f"Output rows: {len(df):,}"
        )

        print(
            f"Output columns: {len(df.columns)}"
        )

        print(
            f"Execution time: {elapsed:.2f} seconds"
        )

        print(
            f"Output file: {self.output_path}"
        )

        return execution_report