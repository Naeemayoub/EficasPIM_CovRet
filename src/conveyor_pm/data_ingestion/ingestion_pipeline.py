
"""
Data ingestion pipeline for the conveyor predictive
maintenance research project.

Responsibilities:
    1. Load and validate configuration.
    2. Discover experimental data files.
    3. Load CSV and Excel datasets.
    4. Standardize and validate sensor measurements.
    5. Identify continuous acquisition segments.
    6. Parse computer vision measurements.
    7. Generate data quality reports.
    8. Save individual and combined datasets.
"""

import json
from pathlib import Path

import pandas as pd
import yaml

from .load_csv import CSVLoader
from .load_excel import ExcelLoader
from .schema import load_schema
from .validate_data import validate_data
from .data_quality import generate_quality_report
from .vision_parser import parse_vision_data
from .acquisition_segments import identify_segments


class IngestionPipeline:

    # ==================================================
    # 1. INITIALIZATION
    # ==================================================

    def __init__(self, config_path, schema_path):

        self.config_path = Path(config_path).resolve()

        self.root = self.config_path.parent.parent

        self.schema_path = Path(schema_path)

        if not self.schema_path.is_absolute():
            self.schema_path = (
                self.root / self.schema_path
            )

        self.schema_path = self.schema_path.resolve()

        self.config = self.load_configuration(
            self.config_path
        )

        self.validate_configuration()

        if not self.schema_path.is_file():
            raise FileNotFoundError(
                f"Sensor schema not found: "
                f"{self.schema_path}"
            )

        storage = self.config["storage"]

        self.validated_dir = (
            self.root / storage["validated_directory"]
        )

        self.rejected_dir = (
            self.root / storage["rejected_directory"]
        )

        self.vision_dir = (
            self.root / storage["vision_directory"]
        )

        self.report_dir = (
            self.root / storage["report_directory"]
        )

        self.output_format = storage.get(
            "output_format", "parquet"
        ).lower()

        self.create_directories()

        print("=" * 65)
        print("CONVEYOR DATA INGESTION PIPELINE")
        print("=" * 65)

        print(f"Project root: {self.root}")
        print(f"Configuration: {self.config_path}")
        print(f"Sensor schema: {self.schema_path}")
        print(f"Output format: {self.output_format}")

    # ==================================================
    # 2. LOAD CONFIGURATION
    # ==================================================

    @staticmethod
    def load_configuration(config_path):

        config_path = Path(config_path)

        if not config_path.is_file():
            raise FileNotFoundError(
                f"Configuration file not found: "
                f"{config_path}"
            )

        try:

            with config_path.open(
                "r",
                encoding="utf-8"
            ) as file:

                config = yaml.safe_load(file)

        except yaml.YAMLError as error:

            raise ValueError(
                f"Invalid YAML configuration: "
                f"{config_path}"
            ) from error

        if config is None:
            raise ValueError(
                f"Configuration file is empty: "
                f"{config_path}"
            )

        if not isinstance(config, dict):
            raise TypeError(
                "Configuration must be a YAML mapping."
            )

        return config

    # ==================================================
    # 3. VALIDATE CONFIGURATION
    # ==================================================

    def validate_configuration(self):

        required_sections = [
            "project",
            "storage",
            "acquisition",
            "sources"
        ]

        for section in required_sections:

            if section not in self.config:
                raise KeyError(
                    f"Missing configuration section: "
                    f"{section}"
                )

            if not isinstance(
                self.config[section], dict
            ):
                raise TypeError(
                    f"Configuration section '{section}' "
                    f"must be a mapping."
                )

        required_storage_keys = [
            "validated_directory",
            "rejected_directory",
            "vision_directory",
            "report_directory"
        ]

        for key in required_storage_keys:

            if key not in self.config["storage"]:
                raise KeyError(
                    f"Missing storage configuration: {key}"
                )

        output_format = self.config["storage"].get(
            "output_format", "parquet"
        ).lower()

        if output_format not in {"csv", "parquet"}:
            raise ValueError(
                f"Unsupported output format: "
                f"{output_format}"
            )

        gap = self.config["acquisition"].get(
            "segment_gap_seconds", 30
        )

        if not isinstance(gap, (int, float)) or gap <= 0:
            raise ValueError(
                "segment_gap_seconds must be positive."
            )

        for name, source in self.config["sources"].items():

            if not isinstance(source, dict):
                raise TypeError(
                    f"Source '{name}' must be a mapping."
                )

            if not source.get("enabled", False):
                continue

            for key in ["type", "schema"]:

                if key not in source:
                    raise KeyError(
                        f"Source '{name}' is missing '{key}'."
                    )

            if (
                "path" not in source
                and "directory" not in source
            ):
                raise KeyError(
                    f"Source '{name}' must define "
                    f"'path' or 'directory'."
                )

    # ==================================================
    # 4. CREATE OUTPUT DIRECTORIES
    # ==================================================

    def create_directories(self):

        directories = [
            self.validated_dir,
            self.rejected_dir,
            self.vision_dir,
            self.report_dir
        ]

        for directory in directories:

            directory.mkdir(
                parents=True,
                exist_ok=True
            )

    # ==================================================
    # 5. DISCOVER INPUT FILES
    # ==================================================

    def discover_files(self, source):

        # Backward-compatible single-file ingestion.
        if "path" in source:

            path = self.root / source["path"]

            if not path.is_file():
                raise FileNotFoundError(
                    f"Input file not found: {path}"
                )

            return [path]

        # Multiple-file ingestion.
        directory = self.root / source["directory"]

        if not directory.is_dir():
            raise FileNotFoundError(
                f"Input directory not found: {directory}"
            )

        source_type = source["type"].lower()

        default_pattern = (
            "*.xlsx" if source_type == "excel"
            else "*.csv"
        )

        pattern = source.get(
            "pattern",
            default_pattern
        )

        files = sorted(
            path
            for path in directory.glob(pattern)
            if path.is_file()
        )

        if not files:
            raise FileNotFoundError(
                f"No files matching '{pattern}' "
                f"found in {directory}"
            )

        return files

    # ==================================================
    # 6. SELECT DATA LOADER
    # ==================================================

    def get_loader(self, path, source):

        path = Path(path)

        source_type = source["type"].lower()

        if not path.is_file():
            raise FileNotFoundError(
                f"Input file not found: {path}"
            )

        if source_type == "csv":

            return CSVLoader(
                path,
                separator=source.get("separator", ","),
                decimal=source.get("decimal", "."),
                encoding=source.get("encoding", "utf-8-sig")
            )

        if source_type == "excel":

            return ExcelLoader(
                path,
                sheet_name=source.get("sheet_name", 0)
            )

        raise ValueError(
            f"Unsupported source type: {source_type}. "
            f"Currently supported: csv and excel."
        )

    # ==================================================
    # 7. SAVE DATAFRAME
    # ==================================================

    def save_dataframe(self, df, directory, name):

        directory = Path(directory)

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        if self.output_format == "parquet":

            output_path = directory / f"{name}.parquet"

            df.to_parquet(
                output_path,
                index=False
            )

        elif self.output_format == "csv":

            output_path = directory / f"{name}.csv"

            df.to_csv(
                output_path,
                index=False
            )

        else:

            raise ValueError(
                f"Unsupported output format: "
                f"{self.output_format}"
            )

        return output_path

    # ==================================================
    # 8. SAVE QUALITY REPORT
    # ==================================================

    def save_quality_report(self, report, file_id):

        report_path = (
            self.report_dir / f"{file_id}_quality.json"
        )

        with report_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=4,
                allow_nan=False
            )

        return report_path

    # ==================================================
    # 9. PROCESS INDIVIDUAL FILE
    # ==================================================

    def process_file(self, source_name, source, path):

        path = Path(path)

        print("\n" + "-" * 65)
        print(f"Processing: {path.name}")
        print("-" * 65)

        # ----------------------------------------------
        # 9.1 Load raw dataset
        # ----------------------------------------------

        loader = self.get_loader(path, source)

        raw_df = loader.load()

        original_rows = len(raw_df)

        print(f"Original observations: {original_rows}")

        # ----------------------------------------------
        # 9.2 Load sensor schema
        # ----------------------------------------------

        schema = load_schema(
            self.schema_path,
            source["schema"]
        )

        # ----------------------------------------------
        # 9.3 Configure timestamps
        # ----------------------------------------------

        timezone = source.get(
            "timezone",
            self.config["project"].get(
                "timezone", "UTC"
            )
        )

        timestamp_column = source.get(
            "timestamp_column",
            "timestamp"
        )

        time_series = source.get(
            "time_series", True
        )

        # ----------------------------------------------
        # 9.4 Validate sensor measurements
        # ----------------------------------------------

        validated, rejected = validate_data(
            raw_df,
            schema,
            timestamp_column=timestamp_column,
            timezone=timezone,
            time_series=time_series,
            source_file=path.name
        )

        validated["data_source"] = source_name

        if len(validated) + len(rejected) != original_rows:

            raise RuntimeError(
                f"Row conservation check failed "
                f"for {path.name}."
            )

        print(f"Validated observations: {len(validated)}")
        print(f"Rejected observations: {len(rejected)}")

        # ----------------------------------------------
        # 9.5 Identify acquisition segments
        # ----------------------------------------------

        if time_series:

            validated = identify_segments(
                validated,
                source_file=path.name,
                gap_threshold_seconds=self.config[
                    "acquisition"
                ].get("segment_gap_seconds", 30)
            )

            # Prevent segment ID collisions between
            # different sensor sources.
            validated["segment_id"] = (
                source_name
                + "_"
                + validated["segment_id"].astype(str)
            )

            print(
                "Acquisition segments:",
                validated["segment_id"].nunique()
            )

        # ----------------------------------------------
        # 9.6 Parse computer vision measurements
        # ----------------------------------------------

        detection_df = None

        vision_columns = {
            "product_distances_raw",
            "product_types_raw"
        }

        if (
            time_series
            and not validated.empty
            and vision_columns.issubset(validated.columns)
        ):

            validated, detection_df = parse_vision_data(
                validated
            )

            print(
                "Available vision observations:",
                int(validated["vision_available"].sum())
            )

            print(
                "Individual product detections:",
                len(detection_df)
            )

        # ----------------------------------------------
        # 9.7 Generate unique output filename
        # ----------------------------------------------

        file_id = f"{source_name}_{path.stem}"

        # ----------------------------------------------
        # 9.8 Save validated dataset
        # ----------------------------------------------

        validated_path = self.save_dataframe(
            validated,
            self.validated_dir,
            file_id
        )

        # ----------------------------------------------
        # 9.9 Save rejected observations
        # ----------------------------------------------

        rejected_path = (
            self.rejected_dir
            / f"{file_id}_rejected.csv"
        )

        rejected.to_csv(
            rejected_path,
            index=False
        )

        # ----------------------------------------------
        # 9.10 Save individual vision detections
        # ----------------------------------------------

        detection_path = None

        if detection_df is not None:

            detection_path = self.save_dataframe(
                detection_df,
                self.vision_dir,
                f"{file_id}_detections"
            )

        # ----------------------------------------------
        # 9.11 Generate data quality report
        # ----------------------------------------------

        report = generate_quality_report(validated)

        report["source"] = source_name

        report["source_file"] = path.name

        report["original_rows"] = int(original_rows)

        report["validated_rows"] = int(len(validated))

        report["rejected_rows"] = int(len(rejected))

        report["validated_file"] = str(validated_path)

        report["rejected_file"] = str(rejected_path)

        report["detection_file"] = (
            str(detection_path)
            if detection_path is not None
            else None
        )

        report_path = self.save_quality_report(
            report,
            file_id
        )

        print(f"Validated file: {validated_path.name}")
        print(f"Quality report: {report_path.name}")

        return validated, report

    # ==================================================
    # 10. RUN COMPLETE INGESTION PIPELINE
    # ==================================================

    def run(self):

        summary = []

        enabled_sources = {
            name: source
            for name, source
            in self.config["sources"].items()
            if source.get("enabled", False)
        }

        if not enabled_sources:

            raise ValueError(
                "No data sources are enabled "
                "in ingestion.yaml."
            )

        for source_name, source in enabled_sources.items():

            print("\n" + "=" * 65)
            print(f"DATA SOURCE: {source_name}")
            print("=" * 65)

            # Discover all files for this source.
            files = self.discover_files(source)

            print(f"Discovered {len(files)} input files.")

            for path in files:
                print(f"  - {path.name}")

            datasets = []

            # Process every file independently.
            for path in files:

                validated, report = self.process_file(
                    source_name,
                    source,
                    path
                )

                datasets.append(validated)

                acquisition = report.get(
                    "acquisition", {}
                )

                vision = report.get(
                    "vision", {}
                )

                summary.append({

                    "source": source_name,

                    "source_file": path.name,

                    "original_rows":
                        report["original_rows"],

                    "validated_rows":
                        report["validated_rows"],

                    "rejected_rows":
                        report["rejected_rows"],

                    "segments":
                        acquisition.get("segments"),

                    "median_interval_s":
                        acquisition.get("median_interval_s"),

                    "maximum_interval_s":
                        acquisition.get("maximum_interval_s"),

                    "vision_available_rows":
                        vision.get("available_rows"),

                    "vision_missing_rows":
                        vision.get("missing_rows"),

                    "total_detections":
                        vision.get("total_detections")
                })

            # Combine validated files from the same source.
            combined = pd.concat(
                datasets,
                ignore_index=True
            )

            if "timestamp" in combined.columns:

                combined = combined.sort_values(
                    "timestamp",
                    kind="stable"
                ).reset_index(drop=True)

                # Flag timestamps duplicated across files.
                combined["combined_duplicate_timestamp"] = (
                    combined["timestamp"].duplicated(
                        keep=False
                    )
                )

            # Save combined dataset.
            combined_path = self.save_dataframe(
                combined,
                self.validated_dir,
                f"{source_name}_combined"
            )

            print("\nCombined dataset saved:")
            print(combined_path)

            print(
                f"Combined observations: {len(combined)}"
            )

        # ----------------------------------------------
        # Save overall ingestion summary
        # ----------------------------------------------

        summary_df = pd.DataFrame(summary)

        summary_path = (
            self.report_dir / "ingestion_summary.csv"
        )

        summary_df.to_csv(
            summary_path,
            index=False
        )

        print("\n" + "=" * 65)
        print("INGESTION COMPLETED")
        print("=" * 65)

        print(
            "Total original observations:",
            summary_df["original_rows"].sum()
        )

        print(
            "Total validated observations:",
            summary_df["validated_rows"].sum()
        )

        print(
            "Total rejected observations:",
            summary_df["rejected_rows"].sum()
        )

        print(f"Summary saved: {summary_path}")

        return summary_df
