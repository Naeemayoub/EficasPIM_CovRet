
"""
Regime-aware robust statistical outlier detection.

PIM_CovRet predictive maintenance framework.

Principles:
    - Fit reference distributions separately.
    - Score measured sensor candidates only.
    - Preserve original measurements.
    - Never automatically assign failure labels.
    - Do not score unsupported operating regimes.
"""

import numpy as np
import pandas as pd


class RegimeAwareOutlierDetector:

    def __init__(
        self,
        sensors,
        threshold=3.5,
        minimum_observations=100,
        speed_band_width_rpm=100.0,
        eligible_regimes=None
    ):

        if not isinstance(sensors, dict) or not sensors:
            raise ValueError(
                "Sensors must be a nonempty mapping."
            )

        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError(
                "Threshold must be finite and positive."
            )

        if minimum_observations < 2:
            raise ValueError(
                "At least two reference observations required."
            )

        if (
            not np.isfinite(speed_band_width_rpm)
            or speed_band_width_rpm <= 0
        ):
            raise ValueError(
                "Speed band width must be positive."
            )

        self.sensors = sensors

        self.threshold = float(threshold)

        self.minimum_observations = int(
            minimum_observations
        )

        self.speed_band_width_rpm = float(
            speed_band_width_rpm
        )

        self.eligible_regimes = (
            list(eligible_regimes)
            if eligible_regimes is not None
            else ["steady_state", "stopped"]
        )

        self.baselines_ = None

        for sensor, settings in sensors.items():

            if settings.get("tail") not in {
                "two_sided", "upper", "lower"
            }:
                raise ValueError(
                    f"Invalid detection tail: {sensor}"
                )

            if settings.get("grouping") not in {
                "regime", "speed", "tension"
            }:
                raise ValueError(
                    f"Invalid grouping: {sensor}"
                )

    # ==================================================
    # 1. INPUT VALIDATION
    # ==================================================

    def _validate_input(self, df):

        required = [
            "operating_regime",
            "motor_direction",
            "regime_motor_speed_rpm"
        ]

        required.extend(self.sensors.keys())

        if any(
            settings["grouping"] == "tension"
            for settings in self.sensors.values()
        ):
            required.append("tension_raw_regime")

        missing = [
            c for c in required
            if c not in df.columns
        ]

        if missing:
            raise KeyError(
                f"Missing outlier columns: {missing}"
            )

        if not df.index.is_unique:
            raise ValueError(
                "DataFrame index must be unique."
            )

        if df.empty:
            raise ValueError(
                "Input dataset is empty."
            )

    @staticmethod
    def _numeric(series):

        return pd.to_numeric(
            series,
            errors="coerce"
        ).replace(
            [np.inf, -np.inf],
            np.nan
        )

    # ==================================================
    # 2. OPERATING CONTEXT
    # ==================================================

    def _build_context(self, df):

        context = pd.DataFrame(
            index=df.index
        )

        context["regime"] = (
            df["operating_regime"]
            .astype("string")
        )

        context["direction"] = (
            df["motor_direction"]
            .astype("string")
        )

        speed = self._numeric(
            df["regime_motor_speed_rpm"]
        ).abs()

        band = (
            np.floor(
                speed / self.speed_band_width_rpm
            ) * self.speed_band_width_rpm
        )

        context["speed_band"] = band

        if "tension_raw_regime" in df.columns:

            context["tension_regime"] = (
                df["tension_raw_regime"]
                .astype("string")
            )

        return context

    def _group_columns(self, grouping):

        if grouping == "regime":

            return ["regime"]

        if grouping == "speed":

            return [
                "regime",
                "direction",
                "speed_band"
            ]

        if grouping == "tension":

            return [
                "regime",
                "direction",
                "tension_regime"
            ]

        raise ValueError(
            f"Unsupported grouping: {grouping}"
        )

    # ==================================================
    # 3. ROBUST REFERENCE STATISTICS
    # ==================================================

    def _calculate_statistics(self, values):

        values = values.dropna()

        count = len(values)

        median = float(values.median())

        mad = float(
            (values - median).abs().median()
        )

        q25 = float(values.quantile(0.25))

        q75 = float(values.quantile(0.75))

        iqr = q75 - q25

        scale = np.nan

        if count < self.minimum_observations:

            method = "insufficient_reference"

        elif mad > 0:

            scale = 1.4826 * mad

            method = "mad"

        elif iqr > 0:

            scale = iqr / 1.349

            method = "iqr"

        else:

            method = "zero_scale"

        return {

            "reference_count": count,

            "reference_median": median,

            "reference_mad": mad,

            "reference_iqr": iqr,

            "reference_scale": scale,

            "scale_method": method
        }

    # ==================================================
    # 4. FIT REFERENCE DISTRIBUTIONS
    # ==================================================

    def fit(self, df):

        self._validate_input(df)

        context = self._build_context(df)

        eligible = context["regime"].isin(
            self.eligible_regimes
        )

        records = []

        for sensor, settings in self.sensors.items():

            group_columns = self._group_columns(
                settings["grouping"]
            )

            work = context[
                group_columns
            ].copy()

            work["value"] = self._numeric(
                df[sensor]
            )

            work = work.loc[
                eligible & work["value"].notna()
            ]

            work = work.dropna(
                subset=group_columns
            )

            grouper = (
                group_columns[0]
                if len(group_columns) == 1
                else group_columns
            )

            for key, group in work.groupby(
                grouper,
                sort=True,
                observed=True
            ):

                if not isinstance(key, tuple):

                    key = (key,)

                record = {

                    "sensor": sensor,

                    "grouping": settings["grouping"],

                    "tail": settings["tail"]
                }

                record.update(
                    dict(zip(group_columns, key))
                )

                record.update(
                    self._calculate_statistics(
                        group["value"]
                    )
                )

                records.append(record)

        if not records:
            raise ValueError(
                "No eligible reference observations."
            )

        self.baselines_ = pd.DataFrame(records)

        return self

    # ==================================================
    # 5. SCORE OBSERVATIONS
    # ==================================================

    def transform(self, df):

        if self.baselines_ is None:
            raise RuntimeError(
                "Call fit() before transform()."
            )

        self._validate_input(df)

        result = df.copy()

        context = self._build_context(df)

        eligible = context["regime"].isin(
            self.eligible_regimes
        )

        all_flags = []

        all_scores = []

        all_deviations = []

        for sensor, settings in self.sensors.items():

            base_name = sensor.removesuffix(
                "_valid"
            )

            score_column = (
                f"{base_name}_robust_z"
            )

            flag_column = (
                f"{base_name}_outlier_flag"
            )

            method_column = (
                f"{base_name}_outlier_method"
            )

            deviation_column = (
                f"{base_name}_zero_scale_deviation_flag"
            )

            group_columns = self._group_columns(
                settings["grouping"]
            )

            references = self.baselines_.loc[
                self.baselines_["sensor"].eq(sensor)
            ].copy()

            lookup_columns = group_columns + [

                "reference_count",

                "reference_median",

                "reference_scale",

                "scale_method"
            ]

            matched = context[
                group_columns
            ].merge(

                references[lookup_columns],

                on=group_columns,

                how="left",

                sort=False,

                validate="many_to_one"
            )

            matched.index = result.index

            values = self._numeric(
                result[sensor]
            )

            median = matched[
                "reference_median"
            ]

            scale = matched[
                "reference_scale"
            ]

            method = matched[
                "scale_method"
            ].astype("string")

            scoreable = (

                eligible

                & values.notna()

                & scale.notna()

                & scale.gt(0)

                & method.isin(["mad", "iqr"])
            )

            score = (
                (values - median)
                / scale.where(scale.gt(0))
            ).where(scoreable)

            # Missing score is not a normal observation.
            flag = pd.Series(
                pd.NA,
                index=result.index,
                dtype="boolean"
            )

            if settings["tail"] == "upper":

                detected = score.gt(
                    self.threshold
                )

            elif settings["tail"] == "lower":

                detected = score.lt(
                    -self.threshold
                )

            else:

                detected = score.abs().gt(
                    self.threshold
                )

            flag.loc[scoreable] = (
                detected.loc[scoreable]
            )

            # Zero MAD and zero IQR do not necessarily
            # imply that all reference values are equal.

            zero_scale = (

                eligible

                & values.notna()

                & median.notna()

                & method.eq("zero_scale").fillna(False)
            )

            deviation = pd.Series(
                pd.NA,
                index=result.index,
                dtype="boolean"
            )

            deviation.loc[zero_scale] = (
                ~np.isclose(

                    values.loc[zero_scale],

                    median.loc[zero_scale],

                    rtol=0,

                    atol=1e-12
                )
            )

            status = pd.Series(

                "no_matching_reference",

                index=result.index,

                dtype="string"
            )

            status.loc[~eligible] = (
                "unsupported_regime"
            )

            status.loc[
                eligible & values.isna()
            ] = "missing_measurement"

            insufficient = (

                eligible

                & values.notna()

                & method.eq(
                    "insufficient_reference"
                ).fillna(False)
            )

            status.loc[insufficient] = (
                "insufficient_reference"
            )

            status.loc[zero_scale] = (
                "zero_scale"
            )

            status.loc[scoreable] = (
                method.loc[scoreable]
            )

            result[score_column] = score

            result[flag_column] = flag

            result[method_column] = status

            result[deviation_column] = deviation

            all_flags.append(flag_column)

            all_scores.append(score_column)

            all_deviations.append(
                deviation_column
            )

        # ==============================================
        # 6. MULTI-SENSOR SUMMARY
        # ==============================================

        flags = result[all_flags]

        scores = result[all_scores]

        result["outlier_scored_sensor_count"] = (

            scores.notna()

            .sum(axis=1)

            .astype(int)
        )

        result["outlier_sensor_count"] = (

            flags.fillna(False)

            .sum(axis=1)

            .astype(int)
        )

        result["maximum_absolute_robust_z"] = (

            scores.abs()

            .max(axis=1)
        )

        result["any_sensor_outlier_flag"] = (

            result["outlier_sensor_count"]

            .gt(0)

            .astype("boolean")

            .mask(
                result["outlier_scored_sensor_count"]
                .eq(0)
            )
        )

        result["zero_scale_deviation_count"] = (

            result[all_deviations]

            .fillna(False)

            .sum(axis=1)

            .astype(int)
        )

        if len(result) != len(df):
            raise RuntimeError(
                "Outlier detection changed row count."
            )

        return result

    # ==================================================
    # 7. EXPORT BASELINE
    # ==================================================

    def get_baseline_table(self):

        if self.baselines_ is None:
            raise RuntimeError(
                "Detector has not been fitted."
            )

        return self.baselines_.copy()