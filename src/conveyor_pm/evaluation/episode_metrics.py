"""
Labelled-episode recognition metrics.

Does not estimate full physical detection delay
from filtered supervised observations.
"""

import numpy as np
import pandas as pd


def longest_consecutive_positive_run(
    timestamps,
    positive,
    interval_seconds=1,
):

    timestamps = pd.to_datetime(
        timestamps, utc=True
    )

    positive = np.asarray(positive, dtype=bool)

    if len(timestamps) != len(positive):
        raise ValueError("Temporal alignment failed.")

    longest = 0
    current = 0
    previous = None

    interval = pd.Timedelta(
        seconds=interval_seconds
    )

    for timestamp, flag in zip(timestamps, positive):

        contiguous = (
            previous is not None
            and timestamp - previous == interval
        )

        if not contiguous:
            current = 0

        if flag:
            current += 1
        else:
            current = 0

        longest = max(longest, current)

        previous = timestamp

    return longest


def labelled_episode_metrics(
    metadata,
    prediction,
    task,
    config,
):

    columns = config["columns"]

    settings = config["episode_evaluation"]

    episode_column = columns["episode"]
    timestamp_column = columns["timestamp"]
    binary_column = columns["binary_target"]
    class_column = columns["encoded_multiclass_target"]

    frame = metadata.copy()

    if len(frame) != len(prediction):
        raise ValueError("Episode prediction alignment failed.")

    frame["_prediction"] = np.asarray(prediction)

    records = []

    for episode_id, group in frame.groupby(
        episode_column,
        sort=True,
    ):

        group = group.sort_values(timestamp_column)

        if group[binary_column].nunique() != 1:
            raise ValueError("Mixed binary episode labels.")

        if group[class_column].nunique() != 1:
            raise ValueError("Mixed multiclass episode labels.")

        true_binary = int(
            group[binary_column].iloc[0]
        )

        true_class = int(
            group[class_column].iloc[0]
        )

        predicted = group["_prediction"].to_numpy()

        positive = predicted != 0

        correct = (
            predicted == true_binary
            if task == "binary"
            else predicted == true_class
        )

        longest_run = longest_consecutive_positive_run(
            group[timestamp_column],
            positive,
            interval_seconds=settings[
                "sampling_interval_seconds"
            ],
        )

        persistent_positive = (
            longest_run
            >= settings["consecutive_positive_bins"]
        )

        records.append({
            "episode_id": episode_id,
            "pair_id": group[columns["pair"]].iloc[0],
            "acquisition_date": group[
                columns["acquisition_date"]
            ].iloc[0],
            "partition": group[
                columns["partition"]
            ].iloc[0],
            "severity": group[
                columns["severity"]
            ].iloc[0],
            "true_binary": true_binary,
            "true_class": true_class,
            "labelled_rows": len(group),
            "positive_fraction": positive.mean(),
            "correct_fraction": correct.mean(),
            "longest_positive_run": longest_run,
            "persistent_positive": persistent_positive,
            "episode_recognized": (
                persistent_positive
                if true_binary == 1
                else not persistent_positive
            ),
            "full_detection_delay_evaluated": False,
        })

    return pd.DataFrame(records)


def summarize_labelled_episodes(report):

    abnormal = report.loc[
        report["true_binary"].eq(1)
    ]

    reference = report.loc[
        report["true_binary"].eq(0)
    ]

    return {
        "abnormal_episodes": len(abnormal),
        "reference_episodes": len(reference),
        "abnormal_episode_detection_rate": (
            abnormal["persistent_positive"].mean()
            if len(abnormal) else np.nan
        ),
        "reference_episode_positive_rate": (
            reference["persistent_positive"].mean()
            if len(reference) else np.nan
        ),
        "mean_abnormal_episode_correct_fraction": (
            abnormal["correct_fraction"].mean()
            if len(abnormal) else np.nan
        ),
        "full_detection_delay_evaluated": False,
    }