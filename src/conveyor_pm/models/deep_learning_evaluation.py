
"""
Classification evaluation for recurrent conveyor models.

Evaluation uses frozen model weights and thresholds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    log_loss,
    brier_score_loss,
    precision_recall_fscore_support,
)

from .sequence_dataset import require
from ..evaluation.classification_metrics import balanced_accuracy_score



def select_binary_threshold(
    targets,
    probabilities,
    config,
    partition="calibration",
):

    require(
        partition == "calibration",
        "Threshold selection requires calibration data.",
    )

    specification = config["threshold_selection"]

    require(
        specification["partition"] == "calibration",
        "Invalid threshold selection partition.",
    )

    def resolve_key(keys):

        for key in keys:

            if key in specification:

                return float(specification[key])

        raise ValueError(
            f"Missing threshold configuration. "
            f"Expected one of {keys}. "
            f"Available keys: {list(specification.keys())}"
        )

    # Support both previous and current YAML conventions.
    threshold_min = resolve_key((
        "min",
        "minimum",
        "threshold_min",
        "min_threshold",
        "minimum_threshold",
        "search_min",
    ))

    threshold_max = resolve_key((
        "max",
        "maximum",
        "threshold_max",
        "max_threshold",
        "maximum_threshold",
        "search_max",
    ))

    threshold_step = resolve_key((
        "step",
        "threshold_step",
        "step_size",
        "search_step",
    ))

    require(
        0 <= threshold_min <= threshold_max <= 1,
        "Invalid threshold search range.",
    )

    require(
        threshold_step > 0,
        "Threshold step must be positive.",
    )

    thresholds = np.arange(
        threshold_min,
        threshold_max + threshold_step / 2,
        threshold_step,
    )

    thresholds = np.round(thresholds, 8)

    thresholds = thresholds[
        thresholds <= threshold_max + 1e-8
    ]

    targets = np.asarray(targets)
    probabilities = np.asarray(probabilities)

    require(
        probabilities.shape == (len(targets), 2),
        "Invalid binary probability dimensions.",
    )

    require(
        np.isfinite(probabilities).all(),
        "Non-finite probabilities.",
    )

    records = []

    positive = probabilities[:, 1]

    for threshold in thresholds:

        prediction = (
            positive >= threshold
        ).astype(np.int64)

        score = f1_score(
            targets,
            prediction,
            zero_division=0,
        )

        records.append({
            "threshold": float(threshold),
            "f1": float(score),
            "distance_from_half": round(
                abs(threshold - 0.5), 8
            ),
        })

    table = pd.DataFrame(records)

    table = table.sort_values(
        [
            "f1",
            "distance_from_half",
            "threshold",
        ],
        ascending=[
            False,
            True,
            True,
        ],
    ).reset_index(drop=True)

    threshold = float(
        table.iloc[0]["threshold"]
    )

    table["selected"] = (
        table["threshold"] == threshold
    )

    return threshold, table


def evaluate_classification(
    targets,
    probabilities,
    task,
    threshold=0.5,
):

    targets = np.asarray(
        targets,
        dtype=np.int64,
    )

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    require(
        len(targets) == len(probabilities),
        "Target and probability length mismatch.",
    )

    if task == "binary":

        labels = [0, 1]

        positive = probabilities[:, 1]

        prediction = (
            positive >= threshold
        ).astype(np.int64)

        matrix = confusion_matrix(
            targets,
            prediction,
            labels=labels,
        )

        tn, fp, fn, tp = (
            matrix.ravel()
        )

        metrics = {
            "accuracy": accuracy_score(
                targets,
                prediction,
            ),
            "balanced_accuracy": (
                balanced_accuracy_score(
                    targets,
                    prediction,
                )
            ),
            "precision": precision_score(
                targets,
                prediction,
                zero_division=0,
            ),
            "recall": recall_score(
                targets,
                prediction,
                zero_division=0,
            ),
            "specificity": (
                tn / (tn + fp)
                if tn + fp > 0
                else np.nan
            ),
            "f1": f1_score(
                targets,
                prediction,
                zero_division=0,
            ),
            "mcc": matthews_corrcoef(
                targets,
                prediction,
            ),
            "roc_auc": roc_auc_score(
                targets,
                positive,
            ),
            "average_precision": (
                average_precision_score(
                    targets,
                    positive,
                )
            ),
            "brier_score": brier_score_loss(
                targets,
                positive,
            ),
            "log_loss": log_loss(
                targets,
                probabilities,
                labels=labels,
            ),
            "threshold": threshold,
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        }

    elif task == "multiclass":

        labels = list(range(7))

        prediction = probabilities.argmax(
            axis=1
        )

        matrix = confusion_matrix(
            targets,
            prediction,
            labels=labels,
        )

        metrics = {
            "accuracy": accuracy_score(
                targets,
                prediction,
            ),
            "balanced_accuracy": (
                balanced_accuracy_score(
                    targets,
                    prediction,
                )
            ),
            "macro_precision": (
                precision_score(
                    targets,
                    prediction,
                    labels=labels,
                    average="macro",
                    zero_division=0,
                )
            ),
            "macro_recall": recall_score(
                targets,
                prediction,
                labels=labels,
                average="macro",
                zero_division=0,
            ),
            "macro_f1": f1_score(
                targets,
                prediction,
                labels=labels,
                average="macro",
                zero_division=0,
            ),
            "weighted_f1": f1_score(
                targets,
                prediction,
                labels=labels,
                average="weighted",
                zero_division=0,
            ),
            "mcc": matthews_corrcoef(
                targets,
                prediction,
            ),
            "roc_auc": roc_auc_score(
                targets,
                probabilities,
                labels=labels,
                multi_class="ovr",
                average="macro",
            ),
            "log_loss": log_loss(
                targets,
                probabilities,
                labels=labels,
            ),
        }

    else:

        raise ValueError(
            f"Unsupported task: {task}"
        )

    return (
        metrics,
        prediction,
        matrix,
    )


def build_prediction_frame(
    dataset,
    probabilities,
    predictions,
    identifiers,
):

    frame = dataset.metadata.copy()

    frame["true_target"] = (
        dataset.targets
    )

    frame["predicted_target"] = (
        predictions
    )

    for index in range(
        probabilities.shape[1]
    ):

        frame[
            f"probability_{index}"
        ] = probabilities[:, index]

    frame["predicted_anomaly_score"] = (
        1.0 - probabilities[:, 0]
    )

    for name, value in identifiers.items():

        frame[name] = value

    return frame


def calculate_per_class_metrics(
    targets,
    predictions,
    task,
    config,
):

    if task == "binary":

        labels = [0, 1]

        names = [
            "reference",
            "synthetic_anomaly",
        ]

    else:

        labels = list(range(7))

        names = [
            "reference",
            "motor_overload",
            "motor_speed_deviation",
            "transmission_deviation",
            "excessive_vibration",
            "thermal_anomaly",
            "combined_anomaly",
        ]

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            targets,
            predictions,
            labels=labels,
            zero_division=0,
        )
    )

    return pd.DataFrame({
        "class_id": labels,
        "class_name": names,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
    })


def calculate_severity_metrics(
    frame,
    config,
):

    severity_column = config[
        "columns"
    ]["severity"]

    abnormal = frame.loc[
        frame["true_target"] != 0
    ]

    records = []

    for severity, group in abnormal.groupby(
        severity_column,
        observed=True,
    ):

        records.append({
            "severity": severity,
            "rows": len(group),
            "anomaly_recall": float(
                group[
                    "predicted_target"
                ].ne(0).mean()
            ),
            "correct_class_fraction": float(
                group[
                    "predicted_target"
                ].eq(
                    group["true_target"]
                ).mean()
            ),
        })

    return pd.DataFrame(records)


def longest_positive_run(
    timestamps,
    positive,
    interval_seconds=1,
):

    longest = 0
    current = 0
    previous = None

    for timestamp, flag in zip(
        timestamps,
        positive,
    ):

        consecutive = (
            previous is not None
            and (
                timestamp - previous
            ).total_seconds()
            == interval_seconds
        )

        if flag:

            current = (
                current + 1
                if consecutive
                else 1
            )

        else:

            current = 0

        longest = max(
            longest,
            current,
        )

        previous = timestamp

    return longest


def calculate_episode_metrics(
    frame,
    config,
):

    columns = config["columns"]

    episode_column = columns[
        "episode"
    ]

    timestamp_column = columns[
        "timestamp"
    ]

    persistence = config[
        "evaluation"
    ]["consecutive_positive_bins"]

    interval = config[
        "sequences"
    ]["sampling_interval_seconds"]

    records = []

    for episode, group in frame.groupby(
        episode_column,
        sort=False,
    ):

        group = group.sort_values(
            timestamp_column
        )

        timestamps = pd.to_datetime(
            group[timestamp_column],
            utc=True,
        )

        positive = group[
            "predicted_target"
        ].ne(0).to_numpy()

        longest = longest_positive_run(
            timestamps,
            positive,
            interval_seconds=interval,
        )

        abnormal = bool(
            group[
                "true_target"
            ].ne(0).any()
        )

        records.append({
            "scenario_episode_id": episode,
            "pair_id": group[
                columns["pair"]
            ].iloc[0],
            "acquisition_date": group[
                columns["date"]
            ].iloc[0],
            "severity": group[
                columns["severity"]
            ].iloc[0],
            "abnormal_episode": abnormal,
            "rows": len(group),
            "longest_positive_run": longest,
            "persistent_alarm": (
                longest >= persistence
            ),
            "predicted_anomaly_fraction": (
                float(positive.mean())
            ),
            "correct_class_fraction": float(
                group[
                    "predicted_target"
                ].eq(
                    group["true_target"]
                ).mean()
            ),
        })

    return pd.DataFrame(records)