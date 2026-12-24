"""Train and evaluate final conventional ML research models."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
)

from cardionexus.annotations import CLASS_NAMES
from cardionexus.research_models import (
    PARAMETER_GRIDS,
    RANDOM_STATE,
    STAGE_ARRAYS,
    fit_model,
    predict_labels,
)


def file_fingerprint(path):
    """Calculate a SHA-256 fingerprint."""

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_features(data, stage):
    """Construct the requested feature stage."""

    waveforms = data["waveforms"]

    auxiliary_key = STAGE_ARRAYS[stage]

    if auxiliary_key is None:
        return waveforms

    return np.column_stack([
        waveforms,
        data[auxiliary_key],
    ])


def load_selected_parameters(
    results_dir,
    family,
    stage,
):
    """Load parameters selected using development folds."""

    path = (
        results_dir
        / f"{family}_{stage}_best.json"
    )

    with path.open("r") as file:
        summary = json.load(file)

    parameters = json.loads(
        summary["parameters"]
    )

    if parameters not in PARAMETER_GRIDS[family]:
        raise ValueError(
            "Selected parameters are not in the research grid."
        )

    return parameters, summary


def predict_probabilities(
    model,
    family,
    features,
):
    """Return probabilities in the canonical N, S, V, F order."""

    probabilities = model.predict_proba(
        features
    )

    if family == "xgboost":

        model_classes = [
            CLASS_NAMES[int(label)]
            for label in model.classes_
        ]

    else:

        model_classes = [
            str(label)
            for label in model.classes_
        ]

    column_order = [
        model_classes.index(label)
        for label in CLASS_NAMES
    ]

    probabilities = probabilities[
        :,
        column_order,
    ]

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Invalid probability values."
        )

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-5,
    ):
        raise ValueError(
            "Probabilities do not sum to one."
        )

    return probabilities


def train_final_model(
    family,
    stage,
    parameters,
    features,
    labels,
    model_path,
    dataset_hash,
    jobs,
    resume,
):
    """Train on all development records or load a saved model."""

    signature = {
        "family": family,
        "stage": stage,
        "parameters": parameters,
        "dataset_hash": dataset_hash,
        "random_state": RANDOM_STATE,
        "class_names": list(CLASS_NAMES),
    }

    if model_path.exists():

        if not resume:
            raise FileExistsError(
                f"Model already exists: {model_path}. "
                "Use --resume to reuse it."
            )

        artifact = joblib.load(
            model_path
        )

        if artifact["signature"] != signature:
            raise ValueError(
                "Saved model does not match "
                "the current experiment."
            )

        print(
            f"Loaded saved model: {model_path}",
            flush=True,
        )

        return artifact["model"]

    print(
        "\nTraining final model on all development records...",
        flush=True,
    )

    model = fit_model(
        family,
        parameters,
        features,
        labels,
        jobs,
    )

    artifact = {
        "signature": signature,
        "model": model,
    }

    temporary_path = model_path.with_suffix(
        ".joblib.tmp"
    )

    joblib.dump(
        artifact,
        temporary_path,
    )

    temporary_path.replace(
        model_path
    )

    print(
        f"Saved model: {model_path}",
        flush=True,
    )

    return model


def calculate_metrics(
    labels,
    predictions,
):
    """Calculate the research evaluation metrics."""

    report = classification_report(
        labels,
        predictions,
        labels=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=list(CLASS_NAMES),
    )

    return {
        "accuracy": float(
            accuracy_score(
                labels,
                predictions,
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                labels,
                predictions,
            )
        ),

        "macro_f1": float(
            f1_score(
                labels,
                predictions,
                labels=list(CLASS_NAMES),
                average="macro",
                zero_division=0,
            )
        ),

        "weighted_f1": float(
            f1_score(
                labels,
                predictions,
                labels=list(CLASS_NAMES),
                average="weighted",
                zero_division=0,
            )
        ),

        "macro_precision": float(
            report["macro avg"]["precision"]
        ),

        "macro_recall": float(
            report["macro avg"]["recall"]
        ),

        "mcc": float(
            matthews_corrcoef(
                labels,
                predictions,
            )
        ),

        "classification_report": report,

        "confusion_matrix": matrix.tolist(),

        "class_names": list(CLASS_NAMES),
    }


def save_predictions(
    output_path,
    test_data,
    labels,
    predictions,
    probabilities,
):
    """Save aligned per-heartbeat predictions."""

    record_ids = test_data["record_ids"]

    if "beat_uids" in test_data.files:

        beat_uids = test_data["beat_uids"]

    elif "beat_uid" in test_data.files:

        beat_uids = test_data["beat_uid"]

    else:

        raise ValueError(
            "Heartbeat identifiers are missing "
            "from the processed dataset."
        )

    if len(set(beat_uids)) != len(labels):
        raise ValueError(
            "Heartbeat identifiers must be unique."
        )

    if not (
        len(record_ids)
        == len(beat_uids)
        == len(labels)
        == len(predictions)
        == len(probabilities)
    ):
        raise ValueError(
            "Prediction rows are not aligned."
        )

    fieldnames = [
        "row_index",
        "beat_uid",
        "record_id",
        "y_true",
        "y_pred",
    ] + [
        f"p_{label}"
        for label in CLASS_NAMES
    ]

    temporary_path = output_path.with_suffix(
        ".csv.tmp"
    )

    with temporary_path.open(
        "w",
        newline="",
    ) as file:

        writer = csv.writer(file)

        writer.writerow(fieldnames)

        for index in range(len(labels)):

            writer.writerow([
                index,
                beat_uids[index],
                record_ids[index],
                labels[index],
                predictions[index],
                *probabilities[index],
            ])

    temporary_path.replace(
        output_path
    )


def save_json(path, content):
    """Atomically save evaluation results."""

    temporary_path = path.with_suffix(
        ".json.tmp"
    )

    with temporary_path.open("w") as file:

        json.dump(
            content,
            file,
            indent=2,
        )

    temporary_path.replace(path)


def evaluate_stage(
    family,
    stage,
    train_data,
    test_data,
    results_dir,
    evaluation_dir,
    models_dir,
    train_hash,
    test_hash,
    jobs,
    resume,
):
    """Train a final model and evaluate held-out predictions."""

    print("\n" + "=" * 60)

    print(f"Model: {family}")
    print(f"Stage: {stage}")

    parameters, development_summary = (
        load_selected_parameters(
            results_dir,
            family,
            stage,
        )
    )

    train_features = load_features(
        train_data,
        stage,
    )

    train_labels = train_data["labels"]

    print(
        f"Selected parameters: {parameters}"
    )

    print(
        f"Development shape: {train_features.shape}"
    )

    print(
        "Development CV Macro F1: "
        f"{development_summary['mean_cv_macro_f1']:.4f}"
    )

    model_path = (
        models_dir
        / f"{family}_{stage}.joblib"
    )

    model = train_final_model(
        family,
        stage,
        parameters,
        train_features,
        train_labels,
        model_path,
        train_hash,
        jobs,
        resume,
    )

    # Held-out data is used only after model training.

    test_features = load_features(
        test_data,
        stage,
    )

    test_labels = test_data["labels"]

    print(
        f"Held-out shape: {test_features.shape}"
    )

    predictions = predict_labels(
        model,
        family,
        test_features,
    )

    probabilities = predict_probabilities(
        model,
        family,
        test_features,
    )

    metrics = calculate_metrics(
        test_labels,
        predictions,
    )

    metrics["model"] = family

    metrics["stage"] = stage

    metrics["parameters"] = parameters

    metrics["train_heartbeats"] = len(train_labels)

    metrics["test_heartbeats"] = len(test_labels)

    metrics["train_dataset_hash"] = train_hash

    metrics["test_dataset_hash"] = test_hash

    metrics["development_macro_f1"] = (
        development_summary["mean_cv_macro_f1"]
    )

    predictions_path = (
        evaluation_dir
        / f"{family}_{stage}_predictions.csv"
    )

    metrics_path = (
        evaluation_dir
        / f"{family}_{stage}_metrics.json"
    )

    save_predictions(
        predictions_path,
        test_data,
        test_labels,
        predictions,
        probabilities,
    )

    save_json(
        metrics_path,
        metrics,
    )

    print("\nHeld-out results:")

    print(
        f"Accuracy: {metrics['accuracy']:.4f}"
    )

    print(
        "Balanced accuracy: "
        f"{metrics['balanced_accuracy']:.4f}"
    )

    print(
        f"Macro F1: {metrics['macro_f1']:.4f}"
    )

    print(
        f"MCC: {metrics['mcc']:.4f}"
    )

    print(
        classification_report(
            test_labels,
            predictions,
            labels=list(CLASS_NAMES),
            digits=4,
            zero_division=0,
        )
    )

    print(
        f"Saved predictions: {predictions_path}"
    )

    print(
        f"Saved metrics: {metrics_path}"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=[
            *PARAMETER_GRIDS,
            "all",
        ],
        default="all",
    )

    parser.add_argument(
        "--stage",
        choices=[
            *STAGE_ARRAYS,
            "all",
        ],
        default="all",
    )

    parser.add_argument(
        "--protocol",
        choices=["benchmark", "patient"],
        default="benchmark",
    )

    parser.add_argument(
        "--jobs",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    args = parser.parse_args()

    data_dir = Path(
        "data/processed/research"
    )

    if args.protocol == "benchmark":

        train_path = (
            data_dir / "benchmark_ds1.npz"
        )

        test_path = (
            data_dir / "benchmark_ds2.npz"
        )

    else:

        train_path = (
            data_dir / "patient_train.npz"
        )

        test_path = (
            data_dir / "patient_test.npz"
        )

    results_dir = (
        Path("results/research")
        / args.protocol
    )

    evaluation_dir = (
        results_dir / "heldout"
    )

    models_dir = (
        Path("models/research")
        / args.protocol
    )

    evaluation_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    models_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_hash = file_fingerprint(
        train_path
    )

    test_hash = file_fingerprint(
        test_path
    )

    families = (
        list(PARAMETER_GRIDS)
        if args.model == "all"
        else [args.model]
    )

    stages = (
        list(STAGE_ARRAYS)
        if args.stage == "all"
        else [args.stage]
    )

    with (
        np.load(
            train_path,
            allow_pickle=False,
        ) as train_data,

        np.load(
            test_path,
            allow_pickle=False,
        ) as test_data,
    ):

        if not set(
            train_data["record_ids"]
        ).isdisjoint(
            test_data["record_ids"]
        ):
            raise ValueError(
                "Training and test recordings overlap."
            )

        for family in families:

            for stage in stages:

                evaluate_stage(
                    family,
                    stage,
                    train_data,
                    test_data,
                    results_dir,
                    evaluation_dir,
                    models_dir,
                    train_hash,
                    test_hash,
                    args.jobs,
                    args.resume,
                )


if __name__ == "__main__":
    main()