
"""
Main synchronization pipeline for PIM_CovRet.
"""

import json
from pathlib import Path

import pandas as pd
import yaml

from .timestamp_alignment import (
    align_timestamps,
    build_regular_time_grid,
    calculate_alignment_statistics
)

from .resampling import (
    resample_sensor_data
)

from .synchronization_quality import (
    generate_synchronization_report,
    generate_segment_summary,
    generate_empty_gap_summary
)


class SynchronizationPipeline:

    def __init__(self, config_path):

        self.config_path = Path(
            config_path
        ).resolve()

        self.root = (
            self.config_path.parent.parent
        )

        if not self.config_path.is_file():

            raise FileNotFoundError(
                self.config_path
            )

        with self.config_path.open(

            "r",

            encoding="utf-8"

        ) as file:

            self.config = yaml.safe_load(file)

        self.validate_configuration()

        storage = self.config["storage"]

        self.input_path = (

            self.root

            / storage["input_file"]
        )

        self.output_directory = (

            self.root

            / storage["output_directory"]
        )

        self.output_path = (

            self.output_directory

            / storage["output_filename"]
        )

        self.report_directory = (

            self.root

            / storage["report_directory"]
        )

        self.output_directory.mkdir(

            parents=True,

            exist_ok=True
        )

        self.report_directory.mkdir(

            parents=True,

            exist_ok=True
        )

    # ==================================================
    # CONFIGURATION VALIDATION
    # ==================================================

    def validate_configuration(self):

        if not isinstance(self.config, dict):

            raise ValueError(
                "Synchronization configuration is empty."
            )

        required_sections = [

            "synchronization",

            "storage",

            "aggregation",

            "vision",

            "clock_correction"
        ]

        for section in required_sections:

            if not isinstance(

                self.config.get(section),

                dict
            ):

                raise ValueError(
                    f"Invalid configuration section: "
                    f"{section}"
                )

        sync = self.config["synchronization"]

        if sync.get("timezone", "UTC") != "UTC":

            raise ValueError(
                "Current implementation requires UTC."
            )

        if sync.get("bin_closed", "left") != "left":

            raise ValueError(
                "Only left-closed bins are supported."
            )

        if sync.get("bin_label", "left") != "left":

            raise ValueError(
                "Only left-labelled bins are supported."
            )

        if sync.get("interpolate", False):

            raise ValueError(
                "Interpolation belongs to preprocessing."
            )

        if sync.get("cross_segment_alignment", False):

            raise ValueError(
                "Cross-segment alignment is prohibited."
            )

        if not sync.get("preserve_empty_bins", True):

            raise ValueError(
                "Empty bins must be preserved."
            )

        if self.config[
            "clock_correction"
        ].get("enabled", False):

            raise NotImplementedError(

                "Independent clock calibration and "
                "segment reconstruction are required "
                "before enabling clock correction."
            )

        vision = self.config["vision"]

        if vision.get("enabled", False):

            if vision.get(

                "selection",

                "latest_valid_observation"

            ) != "latest_valid_observation":

                raise ValueError(
                    "Unsupported vision selection rule."
                )

            if (

                vision.get("forward_fill", False)

                or vision.get("interpolate", False)
            ):

                raise ValueError(
                    "Vision filling is not supported."
                )

        if not self.config.get(
            "quality", {}
        ).get("preserve_short_segments", True):

            raise ValueError(
                "Short segments must be preserved."
            )

    # ==================================================
    # JSON REPORT STORAGE
    # ==================================================

    def save_json_report(
        self,
        report,
        filename
    ):

        path = self.report_directory / filename

        with path.open(

            "w",

            encoding="utf-8"

        ) as file:

            json.dump(

                report,

                file,

                indent=4,

                allow_nan=False
            )

        return path

    # ==================================================
    # MAIN PIPELINE
    # ==================================================

    def run(self):

        print("=" * 70)
        print("PIM_CovRet SYNCHRONIZATION PIPELINE")
        print("=" * 70)

        if not self.input_path.is_file():

            raise FileNotFoundError(

                f"Validated dataset not found: "
                f"{self.input_path}"
            )

        sync = self.config["synchronization"]

        interval = sync[
            "sampling_interval_seconds"
        ]

        segment_column = sync.get(

            "grouping_column",

            "segment_id"
        )

        timestamp_column = sync.get(

            "timestamp_column",

            "timestamp"
        )

        # ----------------------------------------------
        # Step 1: Load validated data.
        # ----------------------------------------------

        print("\n[1/6] Loading validated dataset")

        df = pd.read_parquet(
            self.input_path
        )

        print(f"Source observations: {len(df):,}")

        print(
            f"Source columns: {len(df.columns)}"
        )

        print(

            f"Acquisition segments: "

            f"{df[segment_column].nunique()}"
        )

        # ----------------------------------------------
        # Step 2: Align timestamps.
        # ----------------------------------------------

        print("\n[2/6] Aligning timestamps")

        aligned = align_timestamps(

            df,

            sampling_interval_seconds=interval,

            timestamp_column=timestamp_column,

            segment_column=segment_column
        )

        # Release the original copy.
        del df

        # ----------------------------------------------
        # Step 3: Build segment-wise time grid.
        # ----------------------------------------------

        print("\n[3/6] Building regular time grid")

        grid = build_regular_time_grid(

            aligned,

            sampling_interval_seconds=interval,

            segment_column=segment_column
        )

        alignment_report = (
            calculate_alignment_statistics(

                aligned,

                grid,

                segment_column=segment_column
            )
        )

        print(f"Grid bins: {len(grid):,}")

        print(

            f"Empty bins: "

            f"{grid['empty_bin_flag'].sum():,}"
        )

        # ----------------------------------------------
        # Step 4: Resample all sensor channels.
        # ----------------------------------------------

        print("\n[4/6] Resampling sensor measurements")

        synchronized = resample_sensor_data(

            aligned,

            grid,

            self.config
        )

        source_count = len(aligned)

        del aligned
        del grid

        # ----------------------------------------------
        # Step 5: Generate quality reports.
        # ----------------------------------------------

        print("\n[5/6] Generating quality reports")

        aggregation = self.config["aggregation"]

        sensor_columns = (

            aggregation.get("mean", [])

            + aggregation.get("maximum", [])
        )

        report = generate_synchronization_report(

            synchronized,

            sensor_columns=sensor_columns,

            segment_column=segment_column
        )

        report["alignment"] = alignment_report

        report["sampling_interval_seconds"] = (
            float(interval)
        )

        report["clock_correction_applied"] = False

        report["interpolation_applied"] = False

        report["observation_conservation"] = bool(

            synchronized[
                "source_observation_count"
            ].sum()

            == source_count
        )

        segment_summary = generate_segment_summary(

            synchronized,

            segment_column=segment_column
        )

        gap_summary = generate_empty_gap_summary(

            synchronized,

            segment_column=segment_column
        )

        report["empty_gap_statistics"] = {

            "total_gap_runs":
                int(len(gap_summary)),

            "total_missing_bins":
                int(gap_summary["missing_bins"].sum()),

            "maximum_gap_bins":
                int(gap_summary["missing_bins"].max())
                if not gap_summary.empty else 0,

            "single_bin_gaps":
                int(
                    gap_summary["missing_bins"].eq(1).sum()
                ),

            "two_bin_gaps":
                int(
                    gap_summary["missing_bins"].eq(2).sum()
                ),

            "longer_gap_runs":
                int(
                    gap_summary["missing_bins"].gt(2).sum()
                )
        }

        if (

            report["empty_gap_statistics"][
                "total_missing_bins"
            ]

            != report["empty_bins"]
        ):

            raise RuntimeError(
                "Missing-gap accounting failed."
            )

        # ----------------------------------------------
        # Step 6: Save synchronized dataset.
        # ----------------------------------------------

        print("\n[6/6] Saving synchronized dataset")

        synchronized.to_parquet(

            self.output_path,

            index=False
        )

        self.save_json_report(

            report,

            "synchronization_report.json"
        )

        segment_summary.to_csv(

            self.report_directory

            / "synchronization_segments.csv",

            index=False
        )

        gap_summary.to_csv(

            self.report_directory

            / "empty_bin_gaps.csv",

            index=False
        )

        sensor_summary = pd.DataFrame(

            report["sensor_quality"]

        ).T

        sensor_summary.to_csv(

            self.report_directory

            / "sensor_synchronization_quality.csv"
        )

        print("\n" + "=" * 70)

        print("SYNCHRONIZATION COMPLETED")

        print("=" * 70)

        print(

            f"Output rows: "

            f"{len(synchronized):,}"
        )

        print(

            f"Output columns: "

            f"{len(synchronized.columns)}"
        )

        print(

            f"Temporal coverage: "

            f"{report['temporal_coverage_pct']:.4f}%"
        )

        print(

            f"Observation conservation: "

            f"{report['observation_conservation']}"
        )

        print(f"Dataset saved: {self.output_path}")

        print(

            f"Reports saved: "

            f"{self.report_directory}"
        )

        # Return one consistent object type:
        # a dictionary containing report statistics.
        return report