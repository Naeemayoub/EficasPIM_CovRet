
"""
Training framework for recurrent conveyor classifiers.

Model selection is based exclusively on calibration data.
Evaluation data must never be supplied to the trainer.
"""

from __future__ import annotations

import copy
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch import nn
from sklearn.metrics import f1_score

from .sequence_dataset import require
from .sequence_loader import (
    create_sequence_dataloader,
    calculate_class_weights,
)


def set_random_seed(seed: int) -> None:

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def select_training_device(config: dict):

    training = config["training"]
    requested = training["device"]

    candidates = (
        training["device_priority"]
        if requested == "auto"
        else [requested]
    )

    for name in candidates:

        if name == "mps":

            if torch.backends.mps.is_available():
                return torch.device("mps")

        elif name == "cuda":

            if torch.cuda.is_available():
                return torch.device("cuda")

        elif name == "cpu":

            return torch.device("cpu")

    raise RuntimeError(
        f"No requested device available: {candidates}"
    )


def synchronize_device(device):

    if device.type == "mps":
        torch.mps.synchronize()

    elif device.type == "cuda":
        torch.cuda.synchronize()


def cpu_state_dict(model):

    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


def atomic_torch_save(document, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    torch.save(document, temporary)

    temporary.replace(path)


def capture_random_state():

    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }

    if torch.backends.mps.is_available():

        state["mps"] = (
            torch.mps.get_rng_state()
        )

    if torch.cuda.is_available():

        state["cuda"] = (
            torch.cuda.get_rng_state_all()
        )

    return state


def restore_random_state(state):

    random.setstate(state["python"])

    np.random.set_state(
        state["numpy"]
    )

    torch.set_rng_state(
        state["torch"]
    )

    if (
        "mps" in state
        and torch.backends.mps.is_available()
    ):

        torch.mps.set_rng_state(
            state["mps"]
        )

    if (
        "cuda" in state
        and torch.cuda.is_available()
    ):

        torch.cuda.set_rng_state_all(
            state["cuda"]
        )


def create_loss_function(
    dataset,
    task,
    config,
    device,
):

    if task == "binary":

        require(
            config["training"]["binary_weighting"]
            == "none",
            "Unsupported binary weighting.",
        )

        return nn.BCEWithLogitsLoss()

    if task == "multiclass":

        weighting = config["training"][
            "multiclass_weighting"
        ]

        if weighting == "balanced":

            weights = calculate_class_weights(
                dataset
            ).to(device)

        elif weighting == "none":

            weights = None

        else:

            raise ValueError(
                f"Unsupported weighting: {weighting}"
            )

        return nn.CrossEntropyLoss(
            weight=weights
        )

    raise ValueError(
        f"Unsupported task: {task}"
    )


def classification_score(
    targets,
    predictions,
    task,
):

    if task == "binary":

        return float(
            f1_score(
                targets,
                predictions,
                zero_division=0,
            )
        )

    return float(
        f1_score(
            targets,
            predictions,
            labels=list(range(7)),
            average="macro",
            zero_division=0,
        )
    )


def loss_denominator(
    criterion,
    targets,
):

    if (
        isinstance(
            criterion,
            nn.CrossEntropyLoss,
        )
        and criterion.weight is not None
    ):

        return criterion.weight[
            targets
        ].sum()

    return torch.tensor(
        targets.numel(),
        dtype=torch.float32,
        device=targets.device,
    )


class DeepLearningTrainer:

    def __init__(
        self,
        model,
        config,
        task,
        seed,
        checkpoint_directory,
        device=None,
        run_signature=None,
    ):

        self.model = model
        self.config = config
        self.task = task
        self.seed = int(seed)

        self.device = (
            select_training_device(config)
            if device is None
            else torch.device(device)
        )

        self.directory = Path(
            checkpoint_directory
        )

        self.directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.last_checkpoint = (
            self.directory
            / "last_checkpoint.pt"
        )

        self.best_checkpoint = (
            self.directory
            / "best_model.pt"
        )

        self.run_signature = run_signature

        self.history = []

        self.best_score = -np.inf
        self.best_epoch = 0

        self.epochs_without_improvement = 0

        self.training_seconds = 0.0

        self.best_state = None

    def train_epoch(
        self,
        loader,
        optimizer,
        criterion,
    ):

        self.model.train()

        numerator = torch.zeros(
            (),
            device=self.device,
        )

        denominator = torch.zeros(
            (),
            device=self.device,
        )

        synchronize_device(self.device)

        start = time.perf_counter()

        for batch, (x, y) in enumerate(loader, 1):

            x = x.to(self.device)
            y = y.to(self.device)

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = self.model(x)

            loss = criterion(
                logits,
                y,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=self.config["training"][
                    "gradient_clip_norm"
                ],
                error_if_nonfinite=True,
            )

            optimizer.step()

            if batch == 1 or batch % 25 == 0 or batch == len(loader):
                print(
                    f"  Synchronizing batch {batch}/{len(loader)}",
                    flush=True,
                )

                synchronize_device(self.device)

                print(
                    f"  Completed batch {batch}/{len(loader)} "
                    f"| elapsed={time.perf_counter() - start:.1f}s",
                    flush=True,
                )

            weight = loss_denominator(
                criterion,
                y,
            )

            numerator += (
                loss.detach() * weight
            )

            denominator += weight

        synchronize_device(self.device)

        elapsed = (
            time.perf_counter() - start
        )

        mean_loss = float(
            (numerator / denominator)
            .cpu()
            .item()
        )

        require(
            np.isfinite(mean_loss),
            "Non-finite training loss.",
        )

        return {
            "loss": mean_loss,
            "seconds": elapsed,
            "sequences_per_second": (
                len(loader.dataset) / elapsed
            ),
        }

    def validate_epoch(
        self,
        loader,
        criterion,
    ):

        self.model.eval()

        numerator = torch.zeros(
            (),
            device=self.device,
        )

        denominator = torch.zeros(
            (),
            device=self.device,
        )

        predictions = []

        synchronize_device(self.device)

        start = time.perf_counter()

        with torch.inference_mode():

            for x, y in loader:

                x = x.to(self.device)
                y = y.to(self.device)

                logits = self.model(x)

                loss = criterion(
                    logits,
                    y,
                )

                weight = loss_denominator(
                    criterion,
                    y,
                )

                numerator += (
                    loss.detach() * weight
                )

                denominator += weight

                if self.task == "binary":

                    prediction = (
                        logits >= 0
                    ).long()

                else:

                    prediction = logits.argmax(
                        dim=1
                    )

                predictions.append(
                    prediction.cpu().numpy()
                )

        synchronize_device(self.device)

        elapsed = (
            time.perf_counter() - start
        )

        prediction = np.concatenate(
            predictions
        )

        targets = loader.dataset.targets

        require(
            len(prediction) == len(targets),
            "Calibration prediction count mismatch.",
        )

        score = classification_score(
            targets,
            prediction,
            self.task,
        )

        mean_loss = float(
            (numerator / denominator)
            .cpu()
            .item()
        )

        require(
            np.isfinite(mean_loss),
            "Non-finite calibration loss.",
        )

        return {
            "loss": mean_loss,
            "score": score,
            "seconds": elapsed,
        }

    def save_checkpoint(
        self,
        epoch,
        optimizer,
    ):

        document = {
            "schema_version": 1,
            "run_signature": self.run_signature,
            "epoch": epoch,
            "seed": self.seed,
            "task": self.task,
            "device": str(self.device),
            "model_state": cpu_state_dict(
                self.model
            ),
            "optimizer_state": (
                optimizer.state_dict()
            ),
            "best_state": self.best_state,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "epochs_without_improvement": (
                self.epochs_without_improvement
            ),
            "history": self.history,
            "training_seconds": (
                self.training_seconds
            ),
            "random_state": (
                capture_random_state()
            ),
        }

        atomic_torch_save(
            document,
            self.last_checkpoint,
        )

    def restore_checkpoint(
        self,
        optimizer,
    ):

        # Only load locally generated trusted checkpoints.
        document = torch.load(
            self.last_checkpoint,
            map_location="cpu",
            weights_only=False,
        )

        require(
            document["schema_version"] == 1,
            "Unsupported checkpoint schema.",
        )

        require(
            document["run_signature"]
            == self.run_signature,
            "Checkpoint configuration mismatch.",
        )

        require(
            document["seed"] == self.seed,
            "Checkpoint seed mismatch.",
        )

        require(
            document["task"] == self.task,
            "Checkpoint task mismatch.",
        )

        require(
            document["device"] == str(self.device),
            "Checkpoint device mismatch.",
        )

        self.model.load_state_dict(
            document["model_state"]
        )

        optimizer.load_state_dict(
            document["optimizer_state"]
        )

        self.best_state = document[
            "best_state"
        ]

        self.best_score = document[
            "best_score"
        ]

        self.best_epoch = document[
            "best_epoch"
        ]

        self.epochs_without_improvement = (
            document[
                "epochs_without_improvement"
            ]
        )

        self.history = document[
            "history"
        ]

        self.training_seconds = document[
            "training_seconds"
        ]

        restore_random_state(
            document["random_state"]
        )

        return int(
            document["epoch"]
        ) + 1

    def fit(
        self,
        train_dataset,
        calibration_dataset,
        resume=True,
    ):

        partition_column = self.config[
            "columns"
        ]["partition"]

        require(
            train_dataset.metadata[
                partition_column
            ].eq("train").all(),
            "Invalid training partition.",
        )

        require(
            calibration_dataset.metadata[
                partition_column
            ].eq("calibration").all(),
            "Invalid calibration partition.",
        )

        require(
            train_dataset.task
            == calibration_dataset.task
            == self.task,
            "Classification task mismatch.",
        )

        training = self.config["training"]

        set_random_seed(self.seed)

        self.model.to(self.device)

        criterion = create_loss_function(
            train_dataset,
            self.task,
            self.config,
            self.device,
        )

        require(
            training["optimizer"] == "adamw",
            "Unsupported optimizer.",
        )

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=training["learning_rate"],
            weight_decay=training[
                "weight_decay"
            ],
        )

        calibration_loader = (
            create_sequence_dataloader(
                calibration_dataset,
                self.config,
                partition="calibration",
                seed=self.seed,
            )
        )

        start_epoch = 1

        if (
            resume
            and self.last_checkpoint.exists()
        ):

            start_epoch = (
                self.restore_checkpoint(
                    optimizer
                )
            )

            print(
                f"Resuming at epoch {start_epoch}",
                flush=True,
            )

        for epoch in range(
            start_epoch,
            training["max_epochs"] + 1,
        ):

            if (
                self.epochs_without_improvement
                >= training[
                    "early_stopping_patience"
                ]
            ):

                break

            # Epoch-specific shuffle seed makes
            # batch order reproducible on resume.
            train_loader = (
                create_sequence_dataloader(
                    train_dataset,
                    self.config,
                    partition="train",
                    seed=self.seed + epoch,
                )
            )

            print(f"Starting epoch {epoch}/{training['max_epochs']}", flush=True)
            training_result = (
                self.train_epoch(
                    train_loader,
                    optimizer,
                    criterion,
                )
            )

            print("  Starting calibration", flush=True)
            calibration_result = (
                self.validate_epoch(
                    calibration_loader,
                    criterion,
                )
            )

            score = calibration_result[
                "score"
            ]

            improved = (
                score > self.best_score
            )

            if improved:

                self.best_score = score
                self.best_epoch = epoch

                self.epochs_without_improvement = 0

                self.best_state = (
                    cpu_state_dict(
                        self.model
                    )
                )

                atomic_torch_save(
                    self.best_state,
                    self.best_checkpoint,
                )

            else:

                self.epochs_without_improvement += 1

            epoch_seconds = (
                training_result["seconds"]
                + calibration_result["seconds"]
            )

            self.training_seconds += (
                epoch_seconds
            )

            self.history.append({
                "epoch": epoch,
                "training_loss": (
                    training_result["loss"]
                ),
                "calibration_loss": (
                    calibration_result["loss"]
                ),
                "calibration_f1": score,
                "best_calibration_f1": (
                    self.best_score
                ),
                "training_seconds": (
                    training_result["seconds"]
                ),
                "calibration_seconds": (
                    calibration_result["seconds"]
                ),
                "epoch_seconds": epoch_seconds,
                "training_sequences_per_second": (
                    training_result[
                        "sequences_per_second"
                    ]
                ),
                "improved": improved,
            })

            self.save_checkpoint(
                epoch,
                optimizer,
            )

            pd.DataFrame(
                self.history
            ).to_csv(
                self.directory
                / "learning_curve.csv",
                index=False,
            )

            print(
                f"Epoch {epoch:02d}/"
                f"{training['max_epochs']:02d} | "
                f"train_loss="
                f"{training_result['loss']:.5f} | "
                f"cal_loss="
                f"{calibration_result['loss']:.5f} | "
                f"cal_F1={score:.5f} | "
                f"best={self.best_score:.5f} | "
                f"time={epoch_seconds:.2f}s",
                flush=True,
            )

            del train_loader

        require(
            self.best_state is not None,
            "No valid best checkpoint.",
        )

        self.model.load_state_dict(
            self.best_state
        )

        self.model.eval()

        return {
            "best_epoch": self.best_epoch,
            "epochs_completed": len(
                self.history
            ),
            "best_calibration_f1": (
                self.best_score
            ),
            "training_seconds": (
                self.training_seconds
            ),
            "early_stopped": (
                self.epochs_without_improvement
                >= training[
                    "early_stopping_patience"
                ]
            ),
            "selection_partition": (
                "calibration"
            ),
            "evaluation_used_for_fitting": (
                False
            ),
        }