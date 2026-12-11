"""
Supervised classification evaluation.

Metrics describe synthetic abnormal-condition
recognition, not verified failure prediction.
"""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)


def balanced_accuracy_score(y, prediction):
    """Mean recall over represented true classes, matching sklearn semantics.

    Predictions of absent classes still count as errors for the true class.
    """
    y = np.asarray(y)
    prediction = np.asarray(prediction)
    if y.shape != prediction.shape or y.size == 0:
        raise ValueError("Invalid aligned targets/predictions")
    return float(np.mean([np.mean(prediction[y == c] == c) for c in np.unique(y)]))


def validate_probabilities(y, probabilities, n_classes):

    y = np.asarray(y)
    probabilities = np.asarray(probabilities)

    if y.ndim != 1 or len(y) == 0:
        raise ValueError("Invalid target dimensions.")

    if probabilities.shape != (len(y), n_classes):
        raise ValueError("Probability alignment failed.")

    if not np.isin(y, np.arange(n_classes)).all():
        raise ValueError("Unexpected target labels.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities.")

    if (
        np.any(probabilities < -1e-7)
        or np.any(probabilities > 1 + 1e-7)
    ):
        raise ValueError("Invalid probability range.")

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-5,
    ):
        raise ValueError("Invalid probability normalization.")

    return y, probabilities


def optimize_binary_threshold(
    y,
    probabilities,
    config,
    partition,
):

    if partition != "calibration":
        raise ValueError(
            "Threshold optimization requires calibration data."
        )

    y, probabilities = validate_probabilities(
        y, probabilities, 2
    )

    if set(np.unique(y)) != {0, 1}:
        raise ValueError(
            "Calibration must contain both binary classes."
        )

    settings = config["binary_threshold"]

    if settings["metric"] != "f1":
        raise NotImplementedError(
            "Only F1 threshold selection is implemented."
        )

    thresholds = np.arange(
        settings["minimum"],
        settings["maximum"] + settings["step"] / 2,
        settings["step"],
    )

    thresholds = np.round(thresholds, 8)

    if np.any((thresholds < 0) | (thresholds > 1)):
        raise ValueError("Invalid threshold search range.")

    records = []

    for threshold in thresholds:

        prediction = (
            probabilities[:, 1] >= threshold
        ).astype(int)

        records.append({
            "threshold": float(threshold),
            "f1": f1_score(
                y, prediction, zero_division=0
            ),
            "precision": precision_score(
                y, prediction, zero_division=0
            ),
            "recall": recall_score(
                y, prediction, zero_division=0
            ),
            "balanced_accuracy": balanced_accuracy_score(
                y, prediction
            ),
            "distance_from_default": abs(
                threshold - settings["default"]
            ),
        })

    report = pd.DataFrame(records)

    # Deterministic tie-breaking:
    # prefer thresholds nearest the configured default.
    ranked = report.sort_values(
        [
            "f1",
            "distance_from_default",
            "threshold",
        ],
        ascending=[False, True, True],
    )

    selected = float(ranked.iloc[0]["threshold"])

    report["selected"] = report["threshold"].eq(selected)

    return selected, report


def binary_metrics(y, probabilities, threshold=0.5):

    y, probabilities = validate_probabilities(
        y, probabilities, 2
    )

    score = probabilities[:, 1]

    prediction = (
        score >= threshold
    ).astype(np.int64)

    matrix = confusion_matrix(
        y, prediction, labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    specificity = (
        tn / (tn + fp)
        if tn + fp
        else np.nan
    )

    sensitivity = (
        tp / (tp + fn)
        if tp + fn
        else np.nan
    )

    both_classes = len(np.unique(y)) == 2

    metrics = {
        "rows": len(y),
        "threshold": threshold,
        "accuracy": accuracy_score(y, prediction),
        "balanced_accuracy": (
            balanced_accuracy_score(y, prediction)
            if both_classes else np.nan
        ),
        "precision": precision_score(
            y, prediction, zero_division=0
        ),
        "recall": sensitivity,
        "specificity": specificity,
        "f1": f1_score(
            y, prediction, zero_division=0
        ),
        "mcc": matthews_corrcoef(y, prediction),
        "roc_auc": (
            roc_auc_score(y, score)
            if both_classes else np.nan
        ),
        "average_precision": (
            average_precision_score(y, score)
            if both_classes else np.nan
        ),
        "brier_score": float(
            np.mean((score - y) ** 2)
        ),
        "log_loss": log_loss(
            y, probabilities, labels=[0, 1]
        ),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }

    return metrics, prediction, matrix


def multiclass_metrics(y, probabilities):

    n_classes = probabilities.shape[1]

    y, probabilities = validate_probabilities(
        y, probabilities, n_classes
    )

    labels = np.arange(n_classes)

    prediction = np.argmax(
        probabilities, axis=1
    )

    matrix = confusion_matrix(
        y, prediction, labels=labels
    )

    complete_classes = np.array_equal(
        np.unique(y), labels
    )

    metrics = {
        "rows": len(y),
        "accuracy": accuracy_score(y, prediction),
        "balanced_accuracy": balanced_accuracy_score(
            y, prediction
        ),
        "precision_macro": precision_score(
            y,
            prediction,
            labels=labels,
            average="macro",
            zero_division=0,
        ),
        "recall_macro": recall_score(
            y,
            prediction,
            labels=labels,
            average="macro",
            zero_division=0,
        ),
        "f1_macro": f1_score(
            y,
            prediction,
            labels=labels,
            average="macro",
            zero_division=0,
        ),
        "f1_weighted": f1_score(
            y,
            prediction,
            labels=labels,
            average="weighted",
            zero_division=0,
        ),
        "mcc": matthews_corrcoef(y, prediction),
        "log_loss": log_loss(
            y, probabilities, labels=labels
        ),
        "roc_auc_ovr_macro": (
            roc_auc_score(
                y,
                probabilities,
                labels=labels,
                multi_class="ovr",
                average="macro",
            )
            if complete_classes else np.nan
        ),
    }

    return metrics, prediction, matrix


def per_class_metrics(y, prediction, class_names):

    labels = sorted(class_names)

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y,
            prediction,
            labels=labels,
            zero_division=0,
        )
    )

    return pd.DataFrame({
        "class_id": labels,
        "class_name": [
            class_names[label]
            for label in labels
        ],
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
    })


def severity_metrics(
    metadata,
    prediction,
    task,
    config,
):

    columns = config["columns"]

    frame = metadata.copy()

    frame["_prediction"] = np.asarray(prediction)

    anomaly = frame.loc[
        frame[columns["binary_target"]].eq(1)
    ].copy()

    records = []

    for severity, subset in anomaly.groupby(
        columns["severity"],
        observed=True,
    ):

        detected = subset["_prediction"].ne(0)

        if task == "binary":

            correct = detected

        else:

            correct = subset["_prediction"].eq(
                subset[columns["encoded_multiclass_target"]]
            )

        records.append({
            "severity": severity,
            "abnormal_rows": len(subset),
            "abnormal_episodes": subset[
                columns["episode"]
            ].nunique(),
            "anomaly_detection_recall": detected.mean(),
            "correct_class_recall": correct.mean(),
        })

    return pd.DataFrame(records)


def daily_metrics(
    metadata,
    y,
    probabilities,
    task,
    threshold,
    config,
):

    dates = metadata[
        config["columns"]["acquisition_date"]
    ].to_numpy()

    records = []

    for date in sorted(np.unique(dates)):

        mask = dates == date

        if task == "binary":

            metrics, _, _ = binary_metrics(
                y[mask],
                probabilities[mask],
                threshold,
            )

        else:

            metrics, _, _ = multiclass_metrics(
                y[mask],
                probabilities[mask],
            )

        metrics["acquisition_date"] = date

        metrics["represented_classes"] = len(
            np.unique(y[mask])
        )

        records.append(metrics)

    return pd.DataFrame(records)


def binary_curve_data(y, probabilities):

    y, probabilities = validate_probabilities(
        y, probabilities, 2
    )

    score = probabilities[:, 1]

    fpr, tpr, roc_thresholds = roc_curve(y, score)

    precision, recall, pr_thresholds = (
        precision_recall_curve(y, score)
    )

    roc = pd.DataFrame({
        "false_positive_rate": fpr,
        "true_positive_rate": tpr,
        "threshold": roc_thresholds,
    })

    pr = pd.DataFrame({
        "precision": precision,
        "recall": recall,
        "threshold": np.append(
            pr_thresholds, np.nan
        ),
    })

    return roc, pr