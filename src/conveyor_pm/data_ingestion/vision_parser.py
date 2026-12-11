
"""
Computer vision data parser.

Converts product type and distance arrays into
numerical features and individual detection records.
"""

import json

import numpy as np
import pandas as pd


KNOWN_CLASSES = (
    "WhiteBox",
    "GreenBox",
    "RedBox"
)


def parse_array(value):
    """
    Convert a JSON array into a Python list.

    Missing or invalid arrays return None.
    """

    if isinstance(value, list):
        return value

    if not isinstance(value, str):
        return None

    try:
        result = json.loads(value)

        if isinstance(result, list):
            return result

    except (ValueError, TypeError):
        pass

    return None


def is_missing(value):
    """Check whether a raw vision value is missing."""

    if isinstance(value, list):
        return False

    if isinstance(value, str):
        return not value.strip()

    return bool(pd.isna(value))


def parse_vision_data(df):
    """
    Parse computer vision measurements.

    Parameters
    ----------
    df : pandas.DataFrame
        Validated conveyor measurements.

    Returns
    -------
    df : pandas.DataFrame
        Original measurements with vision features.

    detection_df : pandas.DataFrame
        Individual product detection records.
    """

    df = df.copy()

    required_columns = {
        "timestamp",
        "source_file",
        "source_row",
        "segment_id",
        "product_distances_raw",
        "product_types_raw"
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise KeyError(
            f"Missing vision columns: "
            f"{sorted(missing_columns)}"
        )

    frame_records = []
    detection_records = []

    for row in df.itertuples(index=False):

        raw_distances = row.product_distances_raw
        raw_classes = row.product_types_raw

        distances = parse_array(raw_distances)
        classes = parse_array(raw_classes)

        missing = (
            is_missing(raw_distances)
            or is_missing(raw_classes)
        )

        valid = (
            distances is not None
            and classes is not None
            and len(distances) == len(classes)
        )

        # Validate numerical distance values.
        if valid:

            try:

                distances = [
                    float(value)
                    for value in distances
                ]

                valid = (
                    all(
                        np.isfinite(value)
                        for value in distances
                    )
                    and all(
                        isinstance(value, str)
                        for value in classes
                    )
                )

            except (TypeError, ValueError, OverflowError):

                valid = False

        # Initialize vision features.
        features = {

            "vision_available": valid,

            "vision_missing_flag": missing,

            "vision_parse_error": (
                not missing and not valid
            ),

            "vision_detection_count": np.nan,

            "vision_mean_distance_mm": np.nan,

            "vision_min_distance_mm": np.nan,

            "vision_max_distance_mm": np.nan,

            "vision_other_count": np.nan
        }

        # Initialize known product classes.
        for class_name in KNOWN_CLASSES:

            features[
                f"vision_{class_name}_count"
            ] = np.nan

        # Calculate features for valid observations.
        if valid:

            features["vision_detection_count"] = (
                len(classes)
            )

            for class_name in KNOWN_CLASSES:

                features[
                    f"vision_{class_name}_count"
                ] = classes.count(class_name)

            features["vision_other_count"] = sum(
                name not in KNOWN_CLASSES
                for name in classes
            )

            # Calculate distance statistics.
            if distances:

                features["vision_mean_distance_mm"] = (
                    float(np.mean(distances))
                )

                features["vision_min_distance_mm"] = (
                    float(np.min(distances))
                )

                features["vision_max_distance_mm"] = (
                    float(np.max(distances))
                )

            # Create individual detection records.
            for detection_index, (
                distance,
                class_name
            ) in enumerate(zip(distances, classes)):

                detection_records.append({

                    "timestamp": row.timestamp,

                    "source_file": row.source_file,

                    "source_row": row.source_row,

                    "segment_id": row.segment_id,

                    "detection_index": detection_index,

                    "product_type": class_name,

                    "product_distance_mm": distance
                })

        frame_records.append(features)

    # Define a consistent output schema.
    feature_columns = [
        "vision_available",
        "vision_missing_flag",
        "vision_parse_error",
        "vision_detection_count",
        "vision_mean_distance_mm",
        "vision_min_distance_mm",
        "vision_max_distance_mm",
        "vision_other_count"
    ] + [
        f"vision_{name}_count"
        for name in KNOWN_CLASSES
    ]

    frame_df = pd.DataFrame(
        frame_records,
        columns=feature_columns,
        index=df.index
    )

    # Append features to the original dataset.
    df = pd.concat(
        [df, frame_df],
        axis=1
    )

    # Construct the individual detection table.
    detection_df = pd.DataFrame(

        detection_records,

        columns=[
            "timestamp",
            "source_file",
            "source_row",
            "segment_id",
            "detection_index",
            "product_type",
            "product_distance_mm"
        ]
    )

    return df, detection_df
