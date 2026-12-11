
"""
Inference and serialization for recurrent classifiers.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .sequence_dataset import require

from .sequence_loader import (
    create_sequence_dataloader,
)

from .sequence_preprocessing import (
    SequencePreprocessor,
)

from .recurrent_model import (
    create_recurrent_model,
)

from .deep_learning_trainer import (
    synchronize_device,
    cpu_state_dict,
    atomic_torch_save,
)


def predict_sequence_probabilities(
    model,
    dataset,
    config,
    partition,
    device,
    seed=42,
):

    require(
        dataset.metadata[
            config["columns"]["partition"]
        ].eq(partition).all(),
        "Inference partition mismatch.",
    )

    device = torch.device(device)

    model.to(device)
    model.eval()

    loader = create_sequence_dataloader(
        dataset,
        config,
        partition=partition,
        seed=seed,
        shuffle=False,
    )

    predictions = []

    synchronize_device(device)

    start = time.perf_counter()

    with torch.inference_mode():

        for x, _ in loader:

            x = x.to(device)

            probability = (
                model.predict_proba(x)
            )

            predictions.append(
                probability.cpu().numpy()
            )

    synchronize_device(device)

    elapsed = (
        time.perf_counter() - start
    )

    probabilities = np.concatenate(
        predictions,
        axis=0,
    ).astype(
        np.float64,
        copy=False,
    )

    expected_classes = (
        2 if dataset.task == "binary"
        else 7
    )

    require(
        probabilities.shape
        == (
            len(dataset),
            expected_classes,
        ),
        "Invalid probability dimensions.",
    )

    require(
        np.isfinite(probabilities).all(),
        "Non-finite inference probabilities.",
    )

    require(
        np.all(
            (probabilities >= 0)
            & (probabilities <= 1)
        ),
        "Invalid probability range.",
    )

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-6,
    )

    # Remove small float32 summation errors.
    probabilities /= probabilities.sum(
        axis=1,
        keepdims=True,
    )

    return probabilities, {
        "partition": partition,
        "device": str(device),
        "rows": len(dataset),
        "batch_inference_seconds": elapsed,
        "sequences_per_second": (
            len(dataset) / elapsed
        ),
        "amortized_ms_per_sequence": (
            1000 * elapsed / len(dataset)
        ),
    }


def benchmark_single_sequence(
    model,
    dataset,
    device,
    warmup=10,
    repetitions=50,
):

    require(
        warmup >= 0 and repetitions > 0,
        "Invalid inference repetitions.",
    )

    device = torch.device(device)

    model.to(device)
    model.eval()

    x, _ = dataset[0]

    x = x.unsqueeze(0).to(device)

    durations = []

    with torch.inference_mode():

        for _ in range(warmup):

            model.predict_proba(x)

        synchronize_device(device)

        for _ in range(repetitions):

            synchronize_device(device)

            start = time.perf_counter()

            model.predict_proba(x)

            synchronize_device(device)

            durations.append(
                1000
                * (
                    time.perf_counter()
                    - start
                )
            )

    return {
        "device": str(device),
        "warmup": warmup,
        "repetitions": repetitions,
        "mean_latency_ms": float(
            np.mean(durations)
        ),
        "median_latency_ms": float(
            np.median(durations)
        ),
        "p95_latency_ms": float(
            np.percentile(
                durations,
                95,
            )
        ),
    }


def save_recurrent_artifact(
    model,
    preprocessor,
    config,
    directory,
    metadata,
):

    directory = Path(directory)

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    atomic_torch_save(
        cpu_state_dict(model),
        directory / "model_weights.pt",
    )

    preprocessor.save(
        directory / "preprocessor.json"
    )

    document = {
        **metadata,
        **model.metadata(),
        "schema_version": 1,
        "architecture": config[
            "architecture"
        ],
        "feature_order": (
            preprocessor.output_features
        ),
    }

    with (
        directory / "model_metadata.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            document,
            file,
            indent=2,
            allow_nan=False,
        )

    return {
        "weights_size_mib": (
            (
                directory
                / "model_weights.pt"
            ).stat().st_size
            / 1024 ** 2
        ),
        "deployment_artifact_size_mib": (
            sum(
                (
                    directory / filename
                ).stat().st_size
                for filename in (
                    "model_weights.pt",
                    "preprocessor.json",
                    "model_metadata.json",
                )
            )
            / 1024 ** 2
        ),
    }


def load_recurrent_artifact(
    directory,
    device="cpu",
):

    directory = Path(directory)

    with (
        directory / "model_metadata.json"
    ).open(
        "r",
        encoding="utf-8",
    ) as file:

        metadata = json.load(file)

    require(
        metadata["schema_version"] == 1,
        "Unsupported artifact schema.",
    )

    preprocessor = (
        SequencePreprocessor.load(
            directory / "preprocessor.json"
        )
    )

    require(
        preprocessor.output_features
        == metadata["feature_order"],
        "Artifact feature order mismatch.",
    )

    require(
        preprocessor.input_dimension
        == metadata["input_dimension"],
        "Artifact input dimension mismatch.",
    )

    model = create_recurrent_model(
        algorithm=metadata["algorithm"],
        input_dimension=metadata[
            "input_dimension"
        ],
        task=metadata["task"],
        config={
            "architecture": metadata[
                "architecture"
            ],
        },
    )

    model.load_state_dict(
        torch.load(
            directory / "model_weights.pt",
            map_location="cpu",
            weights_only=True,
        )
    )

    model.to(device)
    model.eval()

    return model, preprocessor, metadata