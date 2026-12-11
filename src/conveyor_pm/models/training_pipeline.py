"""
Integrated supervised training pipeline.

Runs six feature configurations, two algorithms,
and two classification tasks.
"""

from pathlib import Path
import gc
import json
import platform
import time

import numpy as np
import pandas as pd
import sklearn
import xgboost

from .dataset_loader import load_supervised_dataset

from .feature_selection import (
    prepare_feature_experiments,
    summarize_experiments,
)

from .model_preprocessing import (
    prepare_experiment,
    ModelPreprocessor,
)

from .hybrid_model import HybridModel

from ..evaluation.classification_metrics import (
    optimize_binary_threshold,
    binary_metrics,
    multiclass_metrics,
    per_class_metrics,
    severity_metrics,
    daily_metrics,
    binary_curve_data,
)

from ..evaluation.episode_metrics import (
    labelled_episode_metrics,
    summarize_labelled_episodes,
)

from ..evaluation.ablation_analysis import (
    calculate_ablation_results,
)


def attach_model_metadata(frame, model, partition):

    frame = frame.copy()

    frame["model_id"] = model.model_id
    frame["experiment"] = model.experiment
    frame["algorithm"] = model.algorithm
    frame["task"] = model.task
    frame["partition"] = partition

    return frame


def write_json(path, payload):

    Path(path).write_text(
        json.dumps(
            payload,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def evaluate_partition(
    model,
    prepared,
    config,
):

    start = time.perf_counter()

    probabilities = model.predict_proba(
        prepared.X
    )

    elapsed = time.perf_counter() - start

    if model.task == "binary":

        metrics, prediction, matrix = binary_metrics(
            prepared.y,
            probabilities,
            model.threshold,
        )

        names = {
            int(key): value
            for key, value in config["labels"][
                "binary"
            ].items()
        }

    else:

        metrics, prediction, matrix = multiclass_metrics(
            prepared.y,
            probabilities,
        )

        names = {
            int(key): value
            for key, value in config["labels"][
                "encoded_class_names"
            ].items()
        }

    metrics.update({
        "model_id": model.model_id,
        "experiment": model.experiment,
        "algorithm": model.algorithm,
        "task": model.task,
        "partition": prepared.name,
        "predictors": len(model.features),
        "physics_predictors": len(
            model.physics_features
        ),
        "inference_seconds": elapsed,
        "inference_rows_per_second": (
            len(prepared.y) / elapsed
            if elapsed > 0 else np.nan
        ),
    })

    class_report = per_class_metrics(
        prepared.y,
        prediction,
        names,
    )

    severity_report = severity_metrics(
        prepared.metadata,
        prediction,
        model.task,
        config,
    )

    daily_report = daily_metrics(
        prepared.metadata,
        prepared.y,
        probabilities,
        model.task,
        model.threshold,
        config,
    )

    episode_report = labelled_episode_metrics(
        prepared.metadata,
        prediction,
        model.task,
        config,
    )

    episode_summary = summarize_labelled_episodes(
        episode_report
    )

    metrics.update(episode_summary)

    predictions = prepared.metadata.copy()

    predictions["model_id"] = model.model_id
    predictions["task"] = model.task
    predictions["true_target"] = prepared.y
    predictions["predicted_target"] = prediction

    for index in range(probabilities.shape[1]):

        predictions[f"probability_{index}"] = (
            probabilities[:, index]
        )

    predictions["predicted_anomaly_score"] = (
        1.0 - probabilities[:, 0]
    )

    return {
        "metrics": metrics,
        "prediction": prediction,
        "probabilities": probabilities,
        "confusion_matrix": matrix,
        "class_names": names,
        "class_report": class_report,
        "severity_report": severity_report,
        "daily_report": daily_report,
        "episode_report": episode_report,
        "predictions": predictions,
    }


class TrainingPipeline:

    def __init__(self, root, config_path=None):

        self.root = Path(root)
        self.config_path = config_path

    def run(
        self,
        experiments=None,
        algorithms=None,
        tasks=None,
        run_name="benchmark",
    ):

        pipeline_start = time.perf_counter()

        dataset = load_supervised_dataset(
            self.root,
            self.config_path,
        )

        config = dataset.config
        storage = config["storage"]

        if config["model_selection"]["hyperparameter_search"]:
            raise NotImplementedError(
                "Hyperparameter search is disabled "
                "for the initial benchmark."
            )

        groups, selections = prepare_feature_experiments(
            dataset
        )

        experiments = (
            list(config["experiments"])
            if experiments is None
            else list(experiments)
        )

        algorithms = (
            list(config["algorithms"])
            if algorithms is None
            else list(algorithms)
        )

        tasks = (
            list(config["tasks"])
            if tasks is None
            else list(tasks)
        )

        if not set(experiments).issubset(selections):
            raise ValueError("Unknown experiments.")

        if not set(algorithms).issubset(config["algorithms"]):
            raise ValueError("Unknown algorithms.")

        if not set(tasks).issubset(config["tasks"]):
            raise ValueError("Unknown classification tasks.")

        report_dir = (
            self.root
            / storage["report_directory"]
            / run_name
        )

        model_dir = (
            self.root
            / storage["model_directory"]
            / run_name
        )

        prediction_dir = (
            self.root
            / storage["prediction_directory"]
            / run_name
        )

        for directory in (
            report_dir,
            model_dir,
            prediction_dir,
        ):
            directory.mkdir(
                parents=True,
                exist_ok=True,
            )

        execution_path = (
            report_dir / "model_execution_report.json"
        )

        expected_models = (
            len(experiments)
            * len(algorithms)
            * len(tasks)
        )

        write_json(
            execution_path,
            {
                "status": "running",
                "expected_models": expected_models,
                "completed_models": 0,
            },
        )

        dataset.integrity.to_csv(
            report_dir / "model_dataset_integrity.csv",
            index=False,
        )

        summarize_experiments(selections).to_csv(
            report_dir / "model_experiment_features.csv",
            index=False,
        )

        pd.concat(
            [
                selections[name].registry
                for name in experiments
            ],
            ignore_index=True,
        ).to_csv(
            report_dir / "feature_selection_registry.csv",
            index=False,
        )

        write_json(
            report_dir / "training_configuration.json",
            config,
        )

        performance_records = []
        class_records = []
        severity_records = []
        daily_records = []
        episode_records = []
        importance_records = []
        computational_records = []
        threshold_records = []

        completed = 0

        for experiment in experiments:

            selected = selections[
                experiment
            ].selected_features

            for algorithm in algorithms:

                for task in tasks:

                    print(
                        f"\n[{completed + 1}/{expected_models}] "
                        f"{experiment} | {algorithm} | {task}",
                        flush=True,
                    )

                    preprocessing_start = time.perf_counter()

                    preprocessor, prepared = prepare_experiment(
                        dataset=dataset,
                        selected_features=selected,
                        algorithm=algorithm,
                        task=task,
                    )

                    preprocessing_seconds = (
                        time.perf_counter()
                        - preprocessing_start
                    )

                    model = HybridModel(
                        config=config,
                        algorithm=algorithm,
                        task=task,
                        experiment=experiment,
                        selected_features=selected,
                        physics_predictors=(
                            dataset.physics_predictors
                        ),
                    )

                    training_start = time.perf_counter()

                    model.fit(
                        prepared["train"].X,
                        prepared["train"].y,
                    )

                    training_seconds = (
                        time.perf_counter()
                        - training_start
                    )

                    threshold_seconds = 0.0

                    if (
                        task == "binary"
                        and config["binary_threshold"][
                            "optimize_on_calibration"
                        ]
                    ):

                        threshold_start = time.perf_counter()

                        calibration_probabilities = (
                            model.predict_proba(
                                prepared["calibration"].X
                            )
                        )

                        threshold, threshold_report = (
                            optimize_binary_threshold(
                                prepared["calibration"].y,
                                calibration_probabilities,
                                config,
                                partition="calibration",
                            )
                        )

                        model.set_threshold(threshold)

                        threshold_records.append(
                            attach_model_metadata(
                                threshold_report,
                                model,
                                "calibration",
                            )
                        )

                        threshold_seconds = (
                            time.perf_counter()
                            - threshold_start
                        )

                    elif task == "binary":

                        model.set_threshold(
                            config["binary_threshold"]["default"]
                        )

                    artifact_dir = (
                        model_dir / model.model_id
                    )

                    model_path = model.save(
                        artifact_dir
                    )

                    preprocessing_path = (
                        artifact_dir / "preprocessor.json"
                    )

                    preprocessor.save(
                        preprocessing_path
                    )

                    # Serialization replay uses training
                    # observations, not evaluation data.
                    replay_frame = dataset.partition(
                        "train"
                    ).iloc[:100]

                    restored_preprocessor = (
                        ModelPreprocessor.load(
                            preprocessing_path
                        )
                    )

                    restored_model = HybridModel.load(
                        model_path
                    )

                    original_X = preprocessor.transform(
                        replay_frame
                    )

                    restored_X = (
                        restored_preprocessor.transform(
                            replay_frame
                        )
                    )

                    if not np.array_equal(
                        original_X,
                        restored_X,
                        equal_nan=True,
                    ):
                        raise RuntimeError(
                            "Preprocessor replay failed."
                        )

                    if not np.allclose(
                        model.predict_proba(original_X),
                        restored_model.predict_proba(restored_X),
                        atol=1e-7,
                        rtol=1e-6,
                    ):
                        raise RuntimeError(
                            "Classifier replay failed."
                        )

                    del restored_model
                    del restored_preprocessor

                    computational_records.append({
                        "model_id": model.model_id,
                        "experiment": experiment,
                        "algorithm": algorithm,
                        "task": task,
                        "predictors": len(selected),
                        "training_rows": len(
                            prepared["train"].y
                        ),
                        "preprocessing_seconds": (
                            preprocessing_seconds
                        ),
                        "training_seconds": training_seconds,
                        "threshold_selection_seconds": (
                            threshold_seconds
                        ),
                        "model_size_mib": (
                            model_path.stat().st_size
                            / 1024**2
                        ),
                        "serialization_replay_passed": True,
                    })

                    importance_records.append(
                        model.feature_importance()
                    )

                    for partition in (
                        "train",
                        "calibration",
                        "evaluation",
                    ):

                        result = evaluate_partition(
                            model,
                            prepared[partition],
                            config,
                        )

                        performance_records.append(
                            result["metrics"]
                        )

                        for target, key in (
                            (class_records, "class_report"),
                            (severity_records, "severity_report"),
                            (daily_records, "daily_report"),
                            (episode_records, "episode_report"),
                        ):

                            target.append(
                                attach_model_metadata(
                                    result[key],
                                    model,
                                    partition,
                                )
                            )

                        matrix = pd.DataFrame(
                            result["confusion_matrix"],
                            index=[
                                result["class_names"][i]
                                for i in sorted(
                                    result["class_names"]
                                )
                            ],
                            columns=[
                                result["class_names"][i]
                                for i in sorted(
                                    result["class_names"]
                                )
                            ],
                        )

                        matrix.to_csv(
                            report_dir
                            / (
                                f"{model.model_id}__"
                                f"{partition}__confusion.csv"
                            )
                        )

                        if config["reproducibility"][
                            "save_predictions"
                        ]:

                            result["predictions"].to_parquet(
                                prediction_dir
                                / (
                                    f"{model.model_id}__"
                                    f"{partition}.parquet"
                                ),
                                index=False,
                            )

                        if (
                            task == "binary"
                            and partition == "evaluation"
                        ):

                            roc, pr = binary_curve_data(
                                prepared[partition].y,
                                result["probabilities"],
                            )

                            roc.to_csv(
                                report_dir
                                / f"{model.model_id}__roc.csv",
                                index=False,
                            )

                            pr.to_csv(
                                report_dir
                                / f"{model.model_id}__pr.csv",
                                index=False,
                            )

                        metric_name = (
                            "f1"
                            if task == "binary"
                            else "f1_macro"
                        )

                        print(
                            f"  {partition}: "
                            f"accuracy="
                            f"{result['metrics']['accuracy']:.4f}, "
                            f"{metric_name}="
                            f"{result['metrics'][metric_name]:.4f}",
                            flush=True,
                        )

                        del result

                    completed += 1

                    # Incremental checkpoints preserve
                    # completed results if execution stops.
                    pd.DataFrame(
                        performance_records
                    ).to_csv(
                        report_dir / "model_performance.csv",
                        index=False,
                    )

                    pd.DataFrame(
                        computational_records
                    ).to_csv(
                        report_dir
                        / "computational_performance.csv",
                        index=False,
                    )

                    write_json(
                        execution_path,
                        {
                            "status": "running",
                            "expected_models": expected_models,
                            "completed_models": completed,
                        },
                    )

                    del model
                    del prepared
                    del preprocessor

                    gc.collect()

        performance = pd.DataFrame(
            performance_records
        )

        performance.to_csv(
            report_dir / "model_performance.csv",
            index=False,
        )

        performance.loc[
            performance["task"].eq("binary")
        ].to_csv(
            report_dir
            / "binary_classification_results.csv",
            index=False,
        )

        performance.loc[
            performance["task"].eq("multiclass")
        ].to_csv(
            report_dir
            / "multiclass_classification_results.csv",
            index=False,
        )

        reports = {
            "per_class_metrics.csv": class_records,
            "severity_performance.csv": severity_records,
            "daily_performance.csv": daily_records,
            "episode_recognition_results.csv": episode_records,
            "feature_importance.csv": importance_records,
            "threshold_selection.csv": threshold_records,
        }

        for filename, records in reports.items():

            if records:

                pd.concat(
                    records,
                    ignore_index=True,
                ).to_csv(
                    report_dir / filename,
                    index=False,
                )

        ablation = calculate_ablation_results(
            performance
        )

        ablation.to_csv(
            report_dir / "ablation_results.csv",
            index=False,
        )

        if completed != expected_models:
            raise RuntimeError(
                "Incomplete experimental execution."
            )

        if len(performance) != completed * 3:
            raise RuntimeError(
                "Incomplete partition performance records."
            )

        summary = {
            "status": "completed",
            "rows": len(dataset.frame),
            "expected_models": expected_models,
            "completed_models": completed,
            "performance_records": len(performance),
            "experiments": experiments,
            "algorithms": algorithms,
            "tasks": tasks,
            "dataset_integrity_passed": bool(
                dataset.integrity["passed"].all()
            ),
            "serialization_replay_passed": True,
            "evaluation_used_for_fitting": False,
            "evaluation_used_for_threshold_selection": False,
            "hyperparameter_search_performed": False,
            "full_detection_delay_evaluated": False,
            "verified_failures": False,
            "elapsed_seconds": (
                time.perf_counter() - pipeline_start
            ),
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__,
                "xgboost": xgboost.__version__,
            },
        }

        write_json(
            execution_path,
            summary,
        )

        print(
            "\nSupervised training completed.",
            flush=True,
        )

        print(
            json.dumps(summary, indent=2),
            flush=True,
        )

        return performance, summary