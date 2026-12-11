
"""
Memory-efficient PyTorch sequence datasets and DataLoaders.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader

from .sequence_dataset import (
    build_sequence_index,
    require,
)

from .sequence_preprocessing import (
    fit_sequence_preprocessor,
    SequencePreprocessor,
)


class ConveyorSequenceDataset(Dataset):

    def __init__(
        self,
        values: np.ndarray,
        index: pd.DataFrame,
        task: str,
        config: dict,
    ):

        require(
            task in ("binary", "multiclass"),
            f"Unsupported task: {task}",
        )

        require(
            values.ndim == 2,
            "Trajectory values must be two-dimensional.",
        )

        require(
            values.dtype == np.float32,
            "Trajectory values must use float32.",
        )

        require(
            len(index) > 0,
            "Empty sequential dataset.",
        )

        require(
            index["sequence_eligible"].all(),
            "Ineligible sequences supplied to dataset.",
        )

        self.values = values

        self.metadata = index.reset_index(
            drop=True
        ).copy()

        self.task = task

        self.starts = self.metadata[
            "start_position"
        ].to_numpy(
            dtype=np.int64,
            copy=True,
        )

        self.ends = self.metadata[
            "end_position"
        ].to_numpy(
            dtype=np.int64,
            copy=True,
        )

        lengths = self.metadata[
            "sequence_length"
        ].unique()

        require(
            len(lengths) == 1,
            "Mixed sequence lengths in one dataset.",
        )

        self.sequence_length = int(lengths[0])

        require(
            np.all(self.starts >= 0),
            "Negative sequence start position.",
        )

        require(
            np.all(self.ends < len(values)),
            "Sequence exceeds trajectory array.",
        )

        require(
            np.all(
                self.ends - self.starts + 1
                == self.sequence_length
            ),
            "Invalid sequence boundaries.",
        )

        if task == "binary":

            target_column = config[
                "columns"
            ]["binary_target"]

        else:

            target_column = "model_class_id"

        self.targets = self.metadata[
            target_column
        ].to_numpy(
            dtype=np.int64,
            copy=True,
        )

        expected_classes = (
            [0, 1]
            if task == "binary"
            else list(range(7))
        )

        require(
            np.isin(
                self.targets,
                expected_classes,
            ).all(),
            "Invalid sequential targets.",
        )

    def __len__(self) -> int:

        return len(self.targets)

    @property
    def input_dimension(self) -> int:

        return self.values.shape[1]

    def __getitem__(
        self,
        index: int,
    ):

        start = self.starts[index]
        end = self.ends[index]

        sequence = self.values[
            start:end + 1
        ]

        x = torch.from_numpy(sequence)

        if self.task == "binary":

            y = torch.tensor(
                self.targets[index],
                dtype=torch.float32,
            )

        else:

            y = torch.tensor(
                self.targets[index],
                dtype=torch.long,
            )

        return x, y


@dataclass
class PreparedSequenceData:

    configuration: str
    task: str
    sequence_length: int
    preprocessor: SequencePreprocessor
    values: np.ndarray
    datasets: dict[str, ConveyorSequenceDataset]

    @property
    def input_dimension(self) -> int:

        return self.values.shape[1]

    @property
    def trajectory_memory_mib(self) -> float:

        return self.values.nbytes / (1024 ** 2)


def prepare_sequence_data(
    bundle,
    configuration: str,
    task: str,
    sequence_length: int | None = None,
) -> PreparedSequenceData:

    config = bundle.config

    if sequence_length is None:

        sequence_length = config[
            "sequences"
        ]["primary_length"]

    preprocessor = fit_sequence_preprocessor(
        bundle,
        configuration,
    )

    values = preprocessor.transform(
        bundle.trajectories
    )

    require(
        values.flags.c_contiguous,
        "Trajectory array must be contiguous.",
    )

    index = build_sequence_index(
        bundle,
        sequence_length=sequence_length,
    )

    partition_column = config[
        "columns"
    ]["partition"]

    datasets = {}

    for partition in (
        "train",
        "calibration",
        "evaluation",
    ):

        subset = index.loc[
            index[partition_column].eq(partition)
        ].copy()

        require(
            len(subset) > 0,
            f"Empty partition: {partition}",
        )

        retention = float(
            subset["sequence_eligible"].mean()
        )

        require(
            retention >= config["sequences"][
                "minimum_endpoint_retention"
            ],
            f"Insufficient endpoint retention: {partition}",
        )

        subset = subset.loc[
            subset["sequence_eligible"]
        ].copy()

        datasets[partition] = (
            ConveyorSequenceDataset(
                values=values,
                index=subset,
                task=task,
                config=config,
            )
        )

    return PreparedSequenceData(
        configuration=configuration,
        task=task,
        sequence_length=sequence_length,
        preprocessor=preprocessor,
        values=values,
        datasets=datasets,
    )


def create_sequence_dataloader(
    dataset: ConveyorSequenceDataset,
    config: dict,
    partition: str,
    seed: int,
    batch_size: int | None = None,
    shuffle: bool | None = None,
) -> DataLoader:

    require(
        partition in (
            "train",
            "calibration",
            "evaluation",
        ),
        f"Invalid partition: {partition}",
    )

    training = config["training"]

    if batch_size is None:
        batch_size = training["batch_size"]

    require(
        batch_size > 0,
        "Batch size must be positive.",
    )

    if shuffle is None:
        shuffle = partition == "train"

    require(
        partition == "train" or not shuffle,
        "Calibration and evaluation must not shuffle.",
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=training["num_workers"],
        pin_memory=training["pin_memory"],
        drop_last=False,
        generator=generator,
    )


def calculate_class_weights(
    dataset: ConveyorSequenceDataset,
) -> torch.Tensor:

    require(
        dataset.task == "multiclass",
        "Class weighting requires multiclass targets.",
    )

    counts = np.bincount(
        dataset.targets,
        minlength=7,
    )

    require(
        len(counts) == 7
        and np.all(counts > 0),
        "All seven training classes are required.",
    )

    weights = len(dataset) / (7.0 * counts)

    return torch.tensor(
        weights,
        dtype=torch.float32,
    )