
"""
Common recurrent model factory and parameter accounting.
"""

from __future__ import annotations

from torch import nn

from .sequence_dataset import require
from .lstm_model import LSTMModel
from .gru_model import GRUModel


def create_recurrent_model(
    algorithm: str,
    input_dimension: int,
    task: str,
    config: dict,
) -> nn.Module:

    if algorithm == "lstm":

        return LSTMModel(
            input_dimension=input_dimension,
            task=task,
            config=config,
        )

    if algorithm == "gru":

        return GRUModel(
            input_dimension=input_dimension,
            task=task,
            config=config,
        )

    raise ValueError(
        f"Unsupported recurrent algorithm: {algorithm}"
    )


def expected_parameter_count(
    algorithm: str,
    input_dimension: int,
    task: str,
    config: dict,
) -> int:

    require(
        algorithm in ("lstm", "gru"),
        "Unsupported recurrent algorithm.",
    )

    require(
        task in ("binary", "multiclass"),
        "Unsupported classification task.",
    )

    architecture = config["architecture"]

    require(
        not architecture["bidirectional"],
        "Bidirectional parameter accounting unsupported.",
    )

    hidden = int(
        architecture["hidden_size"]
    )

    dense = int(
        architecture["dense_size"]
    )

    layers = int(
        architecture["recurrent_layers"]
    )

    outputs = 1 if task == "binary" else 7

    gates = 4 if algorithm == "lstm" else 3

    recurrent_parameters = 0

    for layer in range(layers):

        channels = (
            input_dimension
            if layer == 0
            else hidden
        )

        recurrent_parameters += (
            gates
            * hidden
            * (channels + hidden + 2)
        )

    classifier_parameters = (
        hidden * dense
        + dense
        + dense * outputs
        + outputs
    )

    return (
        recurrent_parameters
        + classifier_parameters
    )


def create_experiment_model(
    experiment: str,
    input_dimension: int,
    task: str,
    config: dict,
) -> nn.Module:

    require(
        experiment in config["experiments"],
        f"Unknown recurrent experiment: {experiment}",
    )

    specification = config["experiments"][
        experiment
    ]

    model = create_recurrent_model(
        algorithm=specification["algorithm"],
        input_dimension=input_dimension,
        task=task,
        config=config,
    )

    expected = expected_parameter_count(
        algorithm=specification["algorithm"],
        input_dimension=input_dimension,
        task=task,
        config=config,
    )

    require(
        model.trainable_parameters == expected,
        "Unexpected recurrent parameter count.",
    )

    return model