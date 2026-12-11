"""
Daily classification metric audit.
"""

import numpy as np
import pandas as pd

from .statistical_analysis import confusion_counts


def audit_daily_metrics(
    predictions,
    task,
    columns,
):

    n_classes = 2 if task == "binary" else 7

    records = []

    for date, group in predictions.groupby(
        columns["acquisition_date"],
        sort=True,
    ):

        y = group["true_target"].to_numpy()
        predicted = group["predicted_target"].to_numpy()

        matrix = confusion_counts(
            y, predicted, n_classes
        )

        tp = np.diag(matrix).astype(float)

        support = matrix.sum(axis=1)
        predicted_support = matrix.sum(axis=0)

        represented = support > 0

        recall = np.divide(
            tp,
            support,
            out=np.zeros(n_classes),
            where=support > 0,
        )

        f1 = np.divide(
            2 * tp,
            support + predicted_support,
            out=np.zeros(n_classes),
            where=(support + predicted_support) > 0,
        )

        absent_predictions = int(
            predicted_support[~represented].sum()
        )

        records.append({
            "acquisition_date": date,
            "rows": len(group),
            "matched_pairs": group[
                columns["pair"]
            ].nunique(),
            "accuracy": float(
                tp.sum() / matrix.sum()
            ),
            "balanced_accuracy_represented": float(
                recall[represented].mean()
            ),
            "macro_f1_fixed": float(f1.mean()),
            "macro_f1_represented": float(
                f1[represented].mean()
            ),
            "represented_classes": int(
                represented.sum()
            ),
            "expected_classes": n_classes,
            "absent_class_predictions": (
                absent_predictions
            ),
            "absent_class_prediction_fraction": (
                absent_predictions / len(group)
            ),
            "fixed_macro_f1_upper_bound": float(
                represented.sum() / n_classes
            ),
            "complete_class_support": bool(
                represented.all()
            ),
        })

    return pd.DataFrame(records)