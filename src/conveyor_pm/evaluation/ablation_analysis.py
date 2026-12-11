"""
Controlled feature-group ablation.
"""

import numpy as np
import pandas as pd


COMPARISONS = (
    ("E1", "E2", "instantaneous_features"),
    ("E2", "E3", "temporal_features"),
    ("E3", "E4", "vision_without_physics"),
    ("E3", "E5", "physics_without_vision"),
    ("E4", "E6", "physics_with_vision"),
    ("E5", "E6", "vision_with_physics"),
)


def calculate_ablation_results(performance):

    required = {
        "experiment",
        "algorithm",
        "task",
        "partition",
    }

    if not required.issubset(performance.columns):
        raise ValueError(
            "Incomplete performance report."
        )

    evaluation = performance.loc[
        performance["partition"].eq("evaluation")
    ]

    records = []

    for (algorithm, task), group in evaluation.groupby(
        ["algorithm", "task"]
    ):

        if group["experiment"].duplicated().any():
            raise ValueError(
                "Duplicate experiment performance records."
            )

        indexed = group.set_index("experiment")

        metrics = (
            [
                "accuracy",
                "balanced_accuracy",
                "f1",
                "roc_auc",
                "average_precision",
            ]
            if task == "binary"
            else [
                "accuracy",
                "balanced_accuracy",
                "f1_macro",
                "f1_weighted",
                "roc_auc_ovr_macro",
            ]
        )

        for baseline, extended, contribution in COMPARISONS:

            if (
                baseline not in indexed.index
                or extended not in indexed.index
            ):
                continue

            for metric in metrics:

                if metric not in indexed.columns:
                    continue

                before = float(
                    indexed.loc[baseline, metric]
                )

                after = float(
                    indexed.loc[extended, metric]
                )

                if not (
                    np.isfinite(before)
                    and np.isfinite(after)
                ):
                    continue

                difference = after - before

                error_reduction = (
                    100 * difference / (1 - before)
                    if metric in (
                        "accuracy",
                        "balanced_accuracy",
                    )
                    and before < 1
                    else np.nan
                )

                records.append({
                    "algorithm": algorithm,
                    "task": task,
                    "baseline": baseline,
                    "extended": extended,
                    "contribution": contribution,
                    "metric": metric,
                    "baseline_value": before,
                    "extended_value": after,
                    "absolute_difference": difference,
                    "percentage_point_difference": (
                        100 * difference
                    ),
                    "relative_error_reduction_pct": (
                        error_reduction
                    ),
                    "improved": difference > 0,
                })

    return pd.DataFrame(records)