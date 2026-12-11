
"""
Compact causal LSTM classifier for conveyor monitoring.

Supports binary and seven-class classification.
Returns logits for numerically stable loss computation.
"""

from __future__ import annotations

import torch
from torch import nn

from .sequence_dataset import require


class LSTMModel(nn.Module):

    def __init__(
        self,
        input_dimension: int,
        task: str,
        config: dict,
    ):

        super().__init__()

        require(
            input_dimension > 0,
            "Input dimension must be positive.",
        )

        require(
            task in ("binary", "multiclass"),
            f"Unsupported task: {task}",
        )

        architecture = config["architecture"]

        self.input_dimension = int(input_dimension)
        self.task = task
        self.algorithm = "lstm"

        self.hidden_size = int(
            architecture["hidden_size"]
        )

        self.dense_size = int(
            architecture["dense_size"]
        )

        self.recurrent_layers = int(
            architecture["recurrent_layers"]
        )

        self.dropout = float(
            architecture["dropout"]
        )

        self.output_dimension = (
            1 if task == "binary" else 7
        )

        require(
            not architecture["bidirectional"],
            "Only unidirectional models are supported.",
        )

        require(
            self.hidden_size > 0
            and self.dense_size > 0
            and self.recurrent_layers > 0,
            "Invalid architecture dimensions.",
        )

        require(
            0 <= self.dropout < 1,
            "Invalid dropout probability.",
        )

        self.recurrent = nn.LSTM(
            input_size=self.input_dimension,
            hidden_size=self.hidden_size,
            num_layers=self.recurrent_layers,
            batch_first=True,
            bidirectional=False,
            dropout=(
                self.dropout
                if self.recurrent_layers > 1
                else 0.0
            ),
        )

        self.classifier = nn.Sequential(
            nn.Linear(
                self.hidden_size,
                self.dense_size,
            ),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(
                self.dense_size,
                self.output_dimension,
            ),
        )

    def encode(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        require(
            x.ndim == 3,
            "Expected [batch, time, channels].",
        )

        require(
            x.shape[-1] == self.input_dimension,
            "Unexpected input channel count.",
        )

        require(
            x.shape[0] > 0 and x.shape[1] > 0,
            "Empty input sequence.",
        )

        _, (hidden, _) = self.recurrent(x)

        # Last recurrent layer, final time step.
        return hidden[-1]

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        embedding = self.encode(x)

        logits = self.classifier(embedding)

        if self.task == "binary":

            return logits.squeeze(-1)

        return logits

    def predict_proba(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        """
        Probability conversion.

        Caller must use model.eval() and inference_mode()
        for deterministic inference without gradients.
        """

        logits = self.forward(x)

        if self.task == "binary":

            positive = torch.sigmoid(logits)

            return torch.stack(
                [1.0 - positive, positive],
                dim=1,
            )

        return torch.softmax(
            logits,
            dim=1,
        )

    @property
    def trainable_parameters(self) -> int:

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    def metadata(self) -> dict:

        return {
            "algorithm": self.algorithm,
            "task": self.task,
            "input_dimension": self.input_dimension,
            "hidden_size": self.hidden_size,
            "dense_size": self.dense_size,
            "recurrent_layers": self.recurrent_layers,
            "dropout": self.dropout,
            "output_dimension": self.output_dimension,
            "bidirectional": False,
            "trainable_parameters": (
                self.trainable_parameters
            ),
        }