
"""
Train recurrent conveyor classifiers.

Examples:

Pilot:
    python scripts/09d_train_deep_learning.py \
        --experiments E7 \
        --tasks binary \
        --seeds 42 \
        --run-name pilot \
        --calibration-only

Primary benchmark:
    python scripts/09d_train_deep_learning.py \
        --seeds 42 \
        --run-name benchmark
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:

    sys.path.insert(
        0,
        str(ROOT),
    )


from src.conveyor_pm.models.deep_learning_pipeline import (
    DeepLearningPipeline,
)


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Train LSTM and GRU "
            "conveyor classifiers."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=[
            "E7", "E8",
            "E9", "E10",
            "E11", "E12",
        ],
        default=None,
    )

    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=[
            "binary",
            "multiclass",
        ],
        default=None,
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--sequence-length",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--run-name",
        type=str,
        default="benchmark",
    )

    parser.add_argument(
        "--device",
        choices=[
            "auto",
            "cpu",
            "mps",
            "cuda",
        ],
        default=None,
    )

    parser.add_argument(
        "--max-epochs",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--calibration-only",
        action="store_true",
    )

    parser.add_argument(
        "--no-resume",
        action="store_true",
    )

    args = parser.parse_args()

    torch.set_num_threads(2)

    pipeline = DeepLearningPipeline(
        ROOT,
        config_path=args.config,
    )

    if args.device is not None:

        pipeline.config["training"][
            "device"
        ] = args.device

        from src.conveyor_pm.models.deep_learning_trainer import (
            select_training_device,
        )

        pipeline.device = (
            select_training_device(
                pipeline.config
            )
        )

    if args.max_epochs is not None:

        if args.max_epochs <= 0:

            parser.error(
                "--max-epochs must be positive."
            )

        pipeline.config["training"][
            "max_epochs"
        ] = args.max_epochs

    if args.batch_size is not None:

        if args.batch_size <= 0:

            parser.error(
                "--batch-size must be positive."
            )

        pipeline.config["training"][
            "batch_size"
        ] = args.batch_size

    if (
        args.sequence_length is not None
        and args.sequence_length <= 0
    ):

        parser.error(
            "--sequence-length must be positive."
        )

    print("=" * 72)

    print(
        "PART 9.4 — RECURRENT LEARNING BENCHMARK"
    )

    print("=" * 72)

    print(
        f"Device: {pipeline.device}"
    )

    print(
        f"PyTorch: {torch.__version__}"
    )

    print(
        f"Run name: {args.run_name}"
    )

    print(
        f"Batch size: "
        f"{pipeline.config['training']['batch_size']}"
    )

    print(
        f"Maximum epochs: "
        f"{pipeline.config['training']['max_epochs']}"
    )

    print(
        f"Evaluation enabled: "
        f"{not args.calibration_only}"
    )

    report = pipeline.run(
        experiments=args.experiments,
        tasks=args.tasks,
        seeds=args.seeds,
        sequence_length=args.sequence_length,
        run_name=args.run_name,
        resume=not args.no_resume,
        evaluate=not args.calibration_only,
    )

    print("\n" + "=" * 72)

    print(
        json.dumps(
            report,
            indent=2,
        )
    )

    print("=" * 72)


if __name__ == "__main__":

    main()