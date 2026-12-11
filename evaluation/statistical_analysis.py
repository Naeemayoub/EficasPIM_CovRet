"""
File 116 — Paired statistical evaluation.

Resampling unit:
    Matched reference-anomaly parent pair.

Confidence intervals are conditional on the observed
evaluation population and fitted classifiers.
"""

import numpy as np
import pandas as pd


def confusion_counts(y_true, y_pred, n_classes):

    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    if y_true.shape != y_pred.shape:
        raise ValueError("Prediction alignment failed.")

    if y_true.ndim != 1 or len(y_true) == 0:
        raise ValueError("Invalid target dimensions.")

    if not np.isin(y_true, np.arange(n_classes)).all():
        raise ValueError("Unexpected true classes.")

    if not np.isin(y_pred, np.arange(n_classes)).all():
        raise ValueError("Unexpected predicted classes.")

    return np.bincount(
        n_classes * y_true + y_pred,
        minlength=n_classes ** 2,
    ).reshape(n_classes, n_classes)


def metrics_from_confusion(matrix, task):

    matrix = np.asarray(matrix, dtype=float)

    tp = np.diagonal(
        matrix, axis1=-2, axis2=-1
    )

    actual = matrix.sum(axis=-1)
    predicted = matrix.sum(axis=-2)

    total = matrix.sum(axis=(-2, -1))

    accuracy = np.divide(
        tp.sum(axis=-1),
        total,
        out=np.zeros_like(total),
        where=total > 0,
    )

    recall = np.divide(
        tp,
        actual,
        out=np.zeros_like(tp),
        where=actual > 0,
    )

    f1 = np.divide(
        2 * tp,
        actual + predicted,
        out=np.zeros_like(tp),
        where=(actual + predicted) > 0,
    )

    represented = (actual > 0).sum(axis=-1)

    balanced_accuracy = np.divide(
        recall.sum(axis=-1),
        represented,
        out=np.zeros_like(total),
        where=represented > 0,
    )

    result = {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
    }

    if task == "binary":

        result["f1"] = f1[..., 1]
        result["recall"] = recall[..., 1]
        result["specificity"] = recall[..., 0]

    elif task == "multiclass":

        result["f1_macro"] = f1.mean(axis=-1)

    else:

        raise ValueError(f"Unknown task: {task}")

    return result


def align_predictions(baseline, extended, columns):

    keys = [
        columns["episode"],
        columns["parent_timestamp"],
    ]

    metadata = [
        columns["pair"],
        columns["acquisition_date"],
        columns["partition"],
        "true_target",
    ]

    required = keys + metadata + ["predicted_target"]

    left = baseline[required].copy()
    right = extended[required].copy()

    if left[required].isna().any().any():
        raise ValueError("Missing baseline alignment data.")

    if right[required].isna().any().any():
        raise ValueError("Missing extended alignment data.")

    if left.duplicated(keys).any():
        raise ValueError("Duplicate baseline prediction keys.")

    if right.duplicated(keys).any():
        raise ValueError("Duplicate extended prediction keys.")

    merged = left.merge(
        right,
        on=keys,
        how="outer",
        suffixes=("_baseline", "_extended"),
        validate="one_to_one",
        indicator=True,
    )

    if not merged["_merge"].eq("both").all():
        raise ValueError("Prediction populations differ.")

    for name in metadata:

        first = merged[f"{name}_baseline"]
        second = merged[f"{name}_extended"]

        if not first.eq(second).all():
            raise ValueError(
                f"Prediction metadata mismatch: {name}"
            )

        merged[name] = first

    if not merged[columns["partition"]].eq(
        "evaluation"
    ).all():
        raise ValueError("Evaluation predictions required.")

    return merged


def build_pair_confusions(aligned, columns, task):

    n_classes = 2 if task == "binary" else 7

    baseline_matrices = []
    extended_matrices = []
    pair_metadata = []

    for pair_id, group in aligned.groupby(
        columns["pair"], sort=True
    ):

        if group[columns["acquisition_date"]].nunique() != 1:
            raise ValueError("Pair spans multiple dates.")

        if group[columns["episode"]].nunique() != 2:
            raise ValueError("Incomplete matched pair.")

        y = group["true_target"].to_numpy()

        if not (np.any(y == 0) and np.any(y != 0)):
            raise ValueError("Pair lacks reference or anomaly.")

        baseline_matrices.append(
            confusion_counts(
                y,
                group["predicted_target_baseline"],
                n_classes,
            )
        )

        extended_matrices.append(
            confusion_counts(
                y,
                group["predicted_target_extended"],
                n_classes,
            )
        )

        pair_metadata.append({
            "pair_id": pair_id,
            "acquisition_date": group[
                columns["acquisition_date"]
            ].iloc[0],
            "rows": len(group),
        })

    if not pair_metadata:
        raise ValueError("No evaluation pairs.")

    return (
        np.stack(baseline_matrices),
        np.stack(extended_matrices),
        pd.DataFrame(pair_metadata),
    )


def paired_bootstrap(
    baseline,
    extended,
    columns,
    task,
    n_bootstrap=2000,
    confidence=0.95,
    seed=42,
):

    if n_bootstrap < 100:
        raise ValueError("Insufficient bootstrap replicates.")

    if not 0 < confidence < 1:
        raise ValueError("Invalid confidence level.")

    aligned = align_predictions(
        baseline, extended, columns
    )

    first, second, pairs = build_pair_confusions(
        aligned, columns, task
    )

    n_pairs = len(pairs)

    rng = np.random.default_rng(seed)

    # Multinomial counts are equivalent to sampling
    # n_pairs identifiers with replacement.
    weights = rng.multinomial(
        n_pairs,
        np.full(n_pairs, 1 / n_pairs),
        size=n_bootstrap,
    )

    boot_first = np.einsum(
        "bp,pij->bij", weights, first
    )

    boot_second = np.einsum(
        "bp,pij->bij", weights, second
    )

    observed_first = metrics_from_confusion(
        first.sum(axis=0), task
    )

    observed_second = metrics_from_confusion(
        second.sum(axis=0), task
    )

    metrics_first = metrics_from_confusion(
        boot_first, task
    )

    metrics_second = metrics_from_confusion(
        boot_second, task
    )

    alpha = 1 - confidence

    records = []

    for metric in observed_first:

        delta = (
            metrics_second[metric]
            - metrics_first[metric]
        )

        lower, upper = np.quantile(
            delta,
            [alpha / 2, 1 - alpha / 2],
        )

        records.append({
            "metric": metric,
            "baseline_value": float(
                observed_first[metric]
            ),
            "extended_value": float(
                observed_second[metric]
            ),
            "observed_difference": float(
                observed_second[metric]
                - observed_first[metric]
            ),
            "ci_lower": float(lower),
            "ci_upper": float(upper),
            "bootstrap_mean": float(delta.mean()),
            "bootstrap_std": float(
                delta.std(ddof=1)
            ),
            "positive_replicate_fraction": float(
                (delta > 0).mean()
            ),
            "interval_excludes_zero": bool(
                lower > 0 or upper < 0
            ),
            "matched_pairs": n_pairs,
            "acquisition_dates": pairs[
                "acquisition_date"
            ].nunique(),
            "bootstrap_replicates": n_bootstrap,
            "confidence_level": confidence,
            "resampling_unit": "matched_parent_pair",
        })

    return pd.DataFrame(records)


def leave_one_date_out(
    baseline,
    extended,
    columns,
    task,
):

    aligned = align_predictions(
        baseline, extended, columns
    )

    first, second, pairs = build_pair_confusions(
        aligned, columns, task
    )

    records = []

    for date in sorted(
        pairs["acquisition_date"].unique()
    ):

        keep = pairs["acquisition_date"].ne(
            date
        ).to_numpy()

        if not keep.any():
            continue

        matrix_first = first[keep].sum(axis=0)
        matrix_second = second[keep].sum(axis=0)

        metrics_first = metrics_from_confusion(
            matrix_first, task
        )

        metrics_second = metrics_from_confusion(
            matrix_second, task
        )

        for metric in metrics_first:

            records.append({
                "excluded_date": date,
                "metric": metric,
                "remaining_pairs": int(keep.sum()),
                "remaining_rows": int(
                    matrix_first.sum()
                ),
                "represented_classes": int(
                    (matrix_first.sum(axis=1) > 0).sum()
                ),
                "baseline_value": float(
                    metrics_first[metric]
                ),
                "extended_value": float(
                    metrics_second[metric]
                ),
                "difference": float(
                    metrics_second[metric]
                    - metrics_first[metric]
                ),
            })

    return pd.DataFrame(records)