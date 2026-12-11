"""
Sensor availability and severity robustness.
"""

import numpy as np
import pandas as pd

from .statistical_analysis import (
    confusion_counts,
    metrics_from_confusion,
)


def build_availability_table(
    dataset,
    measured_features,
    columns,
):

    keys = [
        columns["episode"],
        columns["parent_timestamp"],
    ]

    measured_features = list(measured_features)

    if not measured_features:
        raise ValueError("No measured sensor predictors.")

    if len(set(measured_features)) != len(measured_features):
        raise ValueError("Duplicate measured predictors.")

    if dataset.duplicated(keys).any():
        raise ValueError("Duplicate dataset keys.")

    values = dataset[measured_features].to_numpy(
        dtype=float,
        na_value=np.nan,
    )

    available = np.isfinite(values).sum(axis=1)

    result = dataset[keys].copy()

    result["available_sensors"] = available

    result["sensor_availability"] = (
        available / len(measured_features)
    )

    result["sensor_missing_fraction"] = (
        1 - result["sensor_availability"]
    )

    result["availability_group"] = np.select(
        [
            available == len(measured_features),
            result["sensor_availability"] >= 0.8,
            result["sensor_availability"] >= 0.6,
        ],
        [
            "complete",
            "high",
            "moderate",
        ],
        default="low",
    )

    return result


def attach_availability(
    predictions,
    availability,
    columns,
):

    keys = [
        columns["episode"],
        columns["parent_timestamp"],
    ]

    result = predictions.merge(
        availability,
        on=keys,
        how="left",
        validate="one_to_one",
    )

    if result["sensor_availability"].isna().any():
        raise ValueError("Missing sensor availability.")

    if len(result) != len(predictions):
        raise ValueError("Availability merge changed rows.")

    return result


def grouped_performance(
    predictions,
    group_columns,
    task,
    columns,
):

    n_classes = 2 if task == "binary" else 7

    records = []

    for key, group in predictions.groupby(
        group_columns,
        observed=True,
        dropna=False,
    ):

        if not isinstance(key, tuple):
            key = (key,)

        y = group["true_target"].to_numpy()
        predicted = group["predicted_target"].to_numpy()

        matrix = confusion_counts(
            y, predicted, n_classes
        )

        metrics = metrics_from_confusion(
            matrix, task
        )

        record = dict(zip(group_columns, key))

        record.update({
            "rows": len(group),
            "matched_pairs": group[
                columns["pair"]
            ].nunique(),
            "episodes": group[
                columns["episode"]
            ].nunique(),
            "acquisition_dates": group[
                columns["acquisition_date"]
            ].nunique(),
            "represented_classes": len(np.unique(y)),
            "reference_rows": int((y == 0).sum()),
            "abnormal_rows": int((y != 0).sum()),
        })

        record.update({
            name: float(value)
            for name, value in metrics.items()
        })

        abnormal = y != 0
        reference = y == 0

        record["anomaly_detection_recall"] = (
            float((predicted[abnormal] != 0).mean())
            if abnormal.any() else np.nan
        )

        record["correct_abnormal_class_recall"] = (
            float(
                (predicted[abnormal] == y[abnormal]).mean()
            )
            if abnormal.any() else np.nan
        )

        record["reference_positive_rate"] = (
            float((predicted[reference] != 0).mean())
            if reference.any() else np.nan
        )

        # Flag sparsely supported groups.
        record["limited_pair_support"] = (
            record["matched_pairs"] < 5
        )

        records.append(record)

    return pd.DataFrame(records)


def evaluate_robustness(
    predictions,
    availability,
    task,
    columns,
):

    frame = attach_availability(
        predictions,
        availability,
        columns,
    )

    availability_report = grouped_performance(
        frame,
        ["availability_group"],
        task,
        columns,
    )

    abnormal = frame.loc[
        frame["true_target"].ne(0)
    ].copy()

    severity_report = grouped_performance(
        abnormal,
        [columns["severity"], "availability_group"],
        task,
        columns,
    )

    class_report = grouped_performance(
        abnormal,
        ["true_target", columns["severity"]],
        task,
        columns,
    )

    return {
        "availability": availability_report,
        "severity_availability": severity_report,
        "class_severity": class_report,
    }