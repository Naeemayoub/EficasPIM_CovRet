
"""
Complete recurrent learning experiment pipeline.

Supports:
- Selected experiments and tasks
- Independent random seeds
- Checkpoint recovery
- Completed-run skipping
- Calibration-only model selection
- Frozen evaluation
"""

from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .sequence_dataset import (
    load_sequence_dataset,
    require,
)

from .sequence_loader import (
    prepare_sequence_data,
    ConveyorSequenceDataset,
)

from .recurrent_model import (
    create_experiment_model,
)

from .deep_learning_trainer import (
    DeepLearningTrainer,
    select_training_device,
    set_random_seed,
)

from .deep_learning_inference import (
    predict_sequence_probabilities,
    benchmark_single_sequence,
    save_recurrent_artifact,
    load_recurrent_artifact,
)

from .deep_learning_evaluation import (
    select_binary_threshold,
    evaluate_classification,
    build_prediction_frame,
    calculate_per_class_metrics,
    calculate_severity_metrics,
    calculate_episode_metrics,
)


def json_default(value):

    if isinstance(value, np.generic):

        return value.item()

    if isinstance(value, Path):

        return str(value)

    raise TypeError(
        f"Unsupported JSON value: {type(value)}"
    )


def write_json(document, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            document,
            file,
            indent=2,
            default=json_default,
            allow_nan=False,
        )

    temporary.replace(path)


def read_json(path):

    with Path(path).open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def hash_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for block in iter(
            lambda: file.read(
                1024 * 1024
            ),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def dataset_fingerprint(root, config):

    storage = config["storage"]

    paths = [
        storage["episode_feature_file"],
        storage["supervised_file"],
        storage["predictor_manifest"],
    ]

    return {
        name: hash_file(root / name)
        for name in paths
    }


def make_run_signature(
    config,
    experiment,
    task,
    seed,
    sequence_length,
    feature_order,
    data_fingerprint,
    device,
):

    document = {
        "config": config,
        "experiment": experiment,
        "task": task,
        "seed": seed,
        "sequence_length": sequence_length,
        "feature_order": feature_order,
        "data_fingerprint": data_fingerprint,
        "device": str(device),
        "pytorch_version": str(
            torch.__version__
        ),
    }

    encoded = json.dumps(
        document,
        sort_keys=True,
        default=json_default,
    ).encode("utf-8")

    return hashlib.sha256(
        encoded
    ).hexdigest()


def add_identifiers(
    frame,
    identifiers,
):

    frame = frame.copy()

    for name, value in identifiers.items():

        frame[name] = value

    return frame


def release_memory(device):

    gc.collect()

    if device.type == "mps":

        torch.mps.synchronize()
        torch.mps.empty_cache()

    elif device.type == "cuda":

        torch.cuda.synchronize()
        torch.cuda.empty_cache()


class DeepLearningPipeline:

    def __init__(
        self,
        root,
        config_path=None,
    ):

        self.root = Path(root)

        self.bundle = load_sequence_dataset(
            self.root,
            config_path=config_path,
        )

        self.config = self.bundle.config

        self.device = (
            select_training_device(
                self.config
            )
        )

        self.data_fingerprint = (
            dataset_fingerprint(
                self.root,
                self.config,
            )
        )

    def run_single(
        self,
        prepared,
        experiment,
        task,
        seed,
        run_name,
        resume=True,
        evaluate=True,
    ):

        config = self.config

        storage = config["storage"]

        algorithm = config[
            "experiments"
        ][experiment]["algorithm"]

        model_id = (
            f"{experiment}__"
            f"{algorithm}__"
            f"{task}__"
            f"seed_{seed}__"
            f"L{prepared.sequence_length}"
        )

        identifiers = {
            "model_id": model_id,
            "experiment": experiment,
            "algorithm": algorithm,
            "configuration": (
                prepared.configuration
            ),
            "task": task,
            "seed": seed,
            "sequence_length": (
                prepared.sequence_length
            ),
        }

        model_dir = (
            self.root
            / storage["model_directory"]
            / run_name
            / model_id
        )

        report_dir = (
            self.root
            / storage["report_directory"]
            / run_name
            / "individual"
            / model_id
        )

        prediction_dir = (
            self.root
            / storage["prediction_directory"]
            / run_name
        )

        for directory in (
            model_dir,
            report_dir,
            prediction_dir,
        ):

            directory.mkdir(
                parents=True,
                exist_ok=True,
            )

        completion_path = (
            report_dir / "completion.json"
        )

        signature = make_run_signature(
            config=config,
            experiment=experiment,
            task=task,
            seed=seed,
            sequence_length=(
                prepared.sequence_length
            ),
            feature_order=(
                prepared.preprocessor
                .output_features
            ),
            data_fingerprint=(
                self.data_fingerprint
            ),
            device=self.device,
        )

        if completion_path.exists():

            completion = read_json(
                completion_path
            )

            require(
                completion["run_signature"]
                == signature,
                "Existing run configuration mismatch. "
                "Use a different run name.",
            )

            if (
                resume
                and completion["status"]
                == "completed"
                and (
                    not evaluate
                    or completion[
                        "evaluation_completed"
                    ]
                )
            ):

                print(
                    f"Skipping completed model: "
                    f"{model_id}",
                    flush=True,
                )

                return completion

        print("\n" + "=" * 72)

        print(
            f"Training {model_id} "
            f"on {self.device}"
        )

        print("=" * 72)

        start = time.perf_counter()

        datasets = {}

        for partition, original in (
            prepared.datasets.items()
        ):

            datasets[partition] = (
                ConveyorSequenceDataset(
                    values=prepared.values,
                    index=original.metadata,
                    task=task,
                    config=config,
                )
            )

        set_random_seed(seed)

        model = create_experiment_model(
            experiment=experiment,
            input_dimension=(
                prepared.input_dimension
            ),
            task=task,
            config=config,
        )

        trainer = DeepLearningTrainer(
            model=model,
            config=config,
            task=task,
            seed=seed,
            checkpoint_directory=(
                model_dir / "checkpoints"
            ),
            device=self.device,
            run_signature=signature,
        )

        training_result = trainer.fit(
            datasets["train"],
            datasets["calibration"],
            resume=resume,
        )

        pd.DataFrame(
            trainer.history
        ).to_csv(
            report_dir
            / "learning_curve.csv",
            index=False,
        )

        calibration_probabilities, (
            calibration_runtime
        ) = predict_sequence_probabilities(
            model,
            datasets["calibration"],
            config,
            partition="calibration",
            device=self.device,
            seed=seed,
        )

        threshold = None

        if task == "binary":

            threshold, threshold_table = (
                select_binary_threshold(
                    datasets[
                        "calibration"
                    ].targets,
                    calibration_probabilities,
                    config,
                    partition="calibration",
                )
            )

            threshold_table.to_csv(
                report_dir
                / "threshold_selection.csv",
                index=False,
            )

        artifact_metadata = {
            **identifiers,
            **training_result,
            "threshold": threshold,
            "run_signature": signature,
            "verified_failures": False,
            "evaluation_used_for_fitting": (
                False
            ),
        }

        sizes = save_recurrent_artifact(
            model=model,
            preprocessor=(
                prepared.preprocessor
            ),
            config=config,
            directory=model_dir,
            metadata=artifact_metadata,
        )

        performance_records = []
        runtime_records = []
        class_records = []
        severity_records = []
        episode_records = []

        partitions = [
            "train",
            "calibration",
        ]

        if evaluate:

            partitions.append(
                "evaluation"
            )

        for partition in partitions:

            dataset = datasets[partition]

            if partition == "calibration":

                probabilities = (
                    calibration_probabilities
                )

                runtime = (
                    calibration_runtime
                )

            else:

                probabilities, runtime = (
                    predict_sequence_probabilities(
                        model,
                        dataset,
                        config,
                        partition=partition,
                        device=self.device,
                        seed=seed,
                    )
                )

            metrics, predictions, matrix = (
                evaluate_classification(
                    dataset.targets,
                    probabilities,
                    task=task,
                    threshold=(
                        threshold
                        if threshold is not None
                        else 0.5
                    ),
                )
            )

            performance_records.append({
                **identifiers,
                "partition": partition,
                "rows": len(dataset),
                **metrics,
            })

            runtime_records.append({
                **identifiers,
                **runtime,
            })

            prediction_frame = (
                build_prediction_frame(
                    dataset,
                    probabilities,
                    predictions,
                    identifiers,
                )
            )

            prediction_frame.to_parquet(
                prediction_dir
                / (
                    f"{model_id}__"
                    f"{partition}.parquet"
                ),
                index=False,
            )

            pd.DataFrame(matrix).to_csv(
                report_dir
                / (
                    f"confusion_matrix__"
                    f"{partition}.csv"
                ),
                index=False,
            )

            partition_identifiers = {
                **identifiers,
                "partition": partition,
            }

            class_records.append(
                add_identifiers(
                    calculate_per_class_metrics(
                        dataset.targets,
                        predictions,
                        task,
                        config,
                    ),
                    partition_identifiers,
                )
            )

            severity_records.append(
                add_identifiers(
                    calculate_severity_metrics(
                        prediction_frame,
                        config,
                    ),
                    partition_identifiers,
                )
            )

            episode_records.append(
                add_identifiers(
                    calculate_episode_metrics(
                        prediction_frame,
                        config,
                    ),
                    partition_identifiers,
                )
            )

            print(
                f"{partition:11s} | "
                f"accuracy="
                f"{metrics['accuracy']:.5f} | "
                f"F1="
                f"{metrics.get('f1', metrics.get('macro_f1')):.5f}",
                flush=True,
            )

        # Inference benchmarking uses calibration
        # inputs, avoiding evaluation-based tuning.

        latency_records = []

        devices = list(
            dict.fromkeys([
                "cpu",
                str(self.device),
            ])
        )

        for device_name in devices:

            latency = (
                benchmark_single_sequence(
                    model,
                    datasets["calibration"],
                    device=device_name,
                )
            )

            latency_records.append({
                **identifiers,
                **latency,
            })

        # Verify model serialization on CPU.

        restored, restored_scaler, _ = (
            load_recurrent_artifact(
                model_dir,
                device="cpu",
            )
        )

        model.to("cpu")
        model.eval()

        x, _ = datasets[
            "calibration"
        ][0]

        x = x.unsqueeze(0)

        with torch.inference_mode():

            original_probability = (
                model.predict_proba(x)
            )

            restored_probability = (
                restored.predict_proba(x)
            )

        torch.testing.assert_close(
            original_probability,
            restored_probability,
            rtol=1e-6,
            atol=1e-7,
        )

        sample = (
            self.bundle.trajectories
            .iloc[:100]
        )

        np.testing.assert_array_equal(
            prepared.preprocessor.transform(
                sample
            ),
            restored_scaler.transform(
                sample
            ),
        )

        computational = {
            **identifiers,
            **training_result,
            **sizes,
            "device": str(self.device),
            "trainable_parameters": (
                model.trainable_parameters
            ),
            "input_dimension": (
                prepared.input_dimension
            ),
            "trajectory_memory_mib": (
                prepared.trajectory_memory_mib
            ),
            "serialization_replay_passed": (
                True
            ),
            "total_run_seconds": (
                time.perf_counter() - start
            ),
        }

        pd.DataFrame(
            performance_records
        ).to_csv(
            report_dir
            / "model_performance.csv",
            index=False,
        )

        pd.DataFrame(
            runtime_records
        ).to_csv(
            report_dir
            / "batch_inference.csv",
            index=False,
        )

        pd.DataFrame(
            latency_records
        ).to_csv(
            report_dir
            / "single_sequence_latency.csv",
            index=False,
        )

        pd.DataFrame(
            [computational]
        ).to_csv(
            report_dir
            / "computational_performance.csv",
            index=False,
        )

        pd.concat(
            class_records,
            ignore_index=True,
        ).to_csv(
            report_dir
            / "per_class_metrics.csv",
            index=False,
        )

        pd.concat(
            severity_records,
            ignore_index=True,
        ).to_csv(
            report_dir
            / "severity_performance.csv",
            index=False,
        )

        pd.concat(
            episode_records,
            ignore_index=True,
        ).to_csv(
            report_dir
            / "episode_recognition_results.csv",
            index=False,
        )

        completion = {
            **identifiers,
            "status": "completed",
            "run_signature": signature,
            "evaluation_completed": evaluate,
            "best_epoch": training_result[
                "best_epoch"
            ],
            "epochs_completed": training_result[
                "epochs_completed"
            ],
            "best_calibration_f1": (
                training_result[
                    "best_calibration_f1"
                ]
            ),
            "threshold": threshold,
            "serialization_replay_passed": True,
            "evaluation_used_for_fitting": False,
            "verified_failures": False,
        }

        write_json(
            completion,
            completion_path,
        )

        del model, restored, trainer
        del datasets, restored_scaler

        release_memory(self.device)

        return completion

    def aggregate_reports(
        self,
        run_name,
    ):

        directory = (
            self.root
            / self.config["storage"][
                "report_directory"
            ]
            / run_name
        )

        individual = (
            directory / "individual"
        )

        filenames = [
            "model_performance.csv",
            "computational_performance.csv",
            "batch_inference.csv",
            "single_sequence_latency.csv",
            "per_class_metrics.csv",
            "severity_performance.csv",
            "episode_recognition_results.csv",
        ]

        completed_directories = [
            path.parent
            for path in individual.glob(
                "*/completion.json"
            )
            if read_json(path)["status"]
            == "completed"
        ]

        for filename in filenames:

            tables = []

            for path in completed_directories:

                source = path / filename

                if source.exists():

                    tables.append(
                        pd.read_csv(source)
                    )

            if tables:

                pd.concat(
                    tables,
                    ignore_index=True,
                ).to_csv(
                    directory / filename,
                    index=False,
                )

        return len(
            completed_directories
        )

    def run(
        self,
        experiments=None,
        tasks=None,
        seeds=None,
        sequence_length=None,
        run_name="benchmark",
        resume=True,
        evaluate=True,
    ):

        start = time.perf_counter()

        config = self.config

        experiments = (
            list(config["experiments"])
            if experiments is None
            else list(dict.fromkeys(experiments))
        )

        tasks = (
            ["binary", "multiclass"]
            if tasks is None
            else list(dict.fromkeys(tasks))
        )

        seeds = (
            config["training"]["seeds"]
            if seeds is None
            else list(dict.fromkeys(seeds))
        )

        if sequence_length is None:

            sequence_length = config[
                "sequences"
            ]["primary_length"]

        require(
            set(experiments).issubset(
                config["experiments"]
            ),
            "Unknown recurrent experiment.",
        )

        require(
            set(tasks).issubset(
                {"binary", "multiclass"}
            ),
            "Unknown classification task.",
        )

        require(
            len(experiments) > 0
            and len(tasks) > 0
            and len(seeds) > 0,
            "Empty benchmark specification.",
        )

        report_dir = (
            self.root
            / config["storage"][
                "report_directory"
            ]
            / run_name
        )

        report_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        write_json(
            config,
            report_dir
            / "training_configuration.json",
        )

        write_json(
            self.data_fingerprint,
            report_dir
            / "dataset_fingerprint.json",
        )

        records = []

        for configuration in (
            "S1",
            "S2",
            "S3",
        ):

            selected = [
                experiment
                for experiment in experiments
                if config["experiments"][
                    experiment
                ]["inputs"] == configuration
            ]

            if not selected:

                continue

            prepared = prepare_sequence_data(
                self.bundle,
                configuration=configuration,
                task="binary",
                sequence_length=sequence_length,
            )

            for experiment in selected:

                for task in tasks:

                    for seed in seeds:

                        result = self.run_single(
                            prepared=prepared,
                            experiment=experiment,
                            task=task,
                            seed=int(seed),
                            run_name=run_name,
                            resume=resume,
                            evaluate=evaluate,
                        )

                        records.append(result)

                        self.aggregate_reports(
                            run_name
                        )

            del prepared

            release_memory(self.device)

        total_completed = (
            self.aggregate_reports(
                run_name
            )
        )

        report = {
            "status": "completed",
            "run_name": run_name,
            "device": str(self.device),
            "requested_runs": (
                len(experiments)
                * len(tasks)
                * len(seeds)
            ),
            "completed_requested_runs": (
                len(records)
            ),
            "total_completed_in_directory": (
                total_completed
            ),
            "experiments": experiments,
            "tasks": tasks,
            "seeds": seeds,
            "sequence_length": (
                sequence_length
            ),
            "evaluation_enabled": evaluate,
            "evaluation_used_for_fitting": (
                False
            ),
            "verified_failures": False,
            "elapsed_seconds": (
                time.perf_counter() - start
            ),
            "pytorch_version": str(
                torch.__version__
            ),
        }

        write_json(
            report,
            report_dir
            / "deep_learning_execution.json",
        )

        return report