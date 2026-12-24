"""Train and evaluate the final research CNN models."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
import torch
from sklearn.metrics import classification_report

from cardionexus.annotations import CLASS_NAMES
from cardionexus.evaluate_research import (
    calculate_metrics,
    save_json,
    save_predictions,
)
from cardionexus.research_cnn import (
    BATCH_SIZE,
    CLASS_TO_INT,
    LEARNING_RATE,
    RANDOM_STATE,
    STAGE_DIMENSIONS,
    calculate_class_weights,
    create_data_loader,
    fit_feature_preprocessor,
    initialize_model,
    select_device,
    set_seed,
    transform_features,
)
from cardionexus.train_research_cnn import (
    capture_rng_state,
    file_fingerprint,
    restore_rng_state,
    save_checkpoint,
    train_epoch,
)

STAGE_ARRAYS = {
    "S1": None,
    "S2": "rr6",
    "S3": "context13",
    "S4": "engineered21",
}


def load_auxiliary_features(data, stage):
    """Load auxiliary features for the requested stage."""

    key = STAGE_ARRAYS[stage]

    if key is None:

        features = np.empty(
            (len(data["labels"]), 0),
            dtype=np.float32,
        )

    else:

        features = data[key].astype(
            np.float32
        )

    expected_shape = (
        len(data["labels"]),
        STAGE_DIMENSIONS[stage],
    )

    if features.shape != expected_shape:
        raise ValueError(
            f"Invalid auxiliary dimensions for {stage}."
        )

    return features


def encode_labels(labels):
    """Encode labels in the canonical class order."""

    return np.asarray(
        [
            CLASS_TO_INT[label]
            for label in labels
        ],
        dtype=np.int64,
    )


def load_development_summary(
    results_dir,
    stage,
):
    """Load the selected CNN training configuration."""

    path = (
        results_dir
        / f"cnn_{stage}_best.json"
    )

    with path.open("r") as file:
        summary = json.load(file)

    parameters = json.loads(
        summary["parameters"]
    )

    epochs = int(
        summary["final_epochs"]
    )

    if (
        epochs != parameters["epochs"]
        or parameters["batch_size"] != BATCH_SIZE
        or parameters["learning_rate"] != LEARNING_RATE
        or epochs < 1
    ):
        raise ValueError(
            "Invalid selected CNN training configuration."
        )

    return summary, epochs


def save_preprocessor(
    path,
    imputer,
    scaler,
    signature,
):
    """Save the fitted auxiliary preprocessing objects."""

    artifact = {
        "signature": signature,
        "imputer": imputer,
        "scaler": scaler,
    }

    temporary_path = path.with_suffix(
        ".joblib.tmp"
    )

    joblib.dump(
        artifact,
        temporary_path,
    )

    temporary_path.replace(path)


def train_final_cnn(
    stage,
    train_data,
    epochs,
    device,
    model_path,
    preprocessor_path,
    dataset_hash,
    resume,
):
    """Train the final CNN using all development records."""

    signature = {
        "stage": stage,
        "dataset_hash": dataset_hash,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "sklearn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
        "epochs": epochs,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "auxiliary_features": STAGE_DIMENSIONS[stage],
        "class_names": list(CLASS_NAMES),
    }

    checkpoint = None

    if model_path.exists():

        if not resume:
            raise FileExistsError(
                f"Checkpoint exists: {model_path}. "
                "Use --resume to continue."
            )

        checkpoint = torch.load(
            model_path,
            map_location="cpu",
            weights_only=True,
        )

        if checkpoint["signature"] != signature:
            raise ValueError(
                "Saved checkpoint does not match "
                "the current experiment."
            )

    waveforms = train_data[
        "waveforms"
    ].astype(np.float32)

    labels = encode_labels(
        train_data["labels"]
    )

    auxiliary = load_auxiliary_features(
        train_data,
        stage,
    )

    # Fit preprocessing using all development rows only.

    imputer, scaler = fit_feature_preprocessor(
        auxiliary
    )

    auxiliary = transform_features(
        auxiliary,
        imputer,
        scaler,
    )

    train_loader = create_data_loader(
        waveforms,
        auxiliary,
        labels,
        shuffle=True,
    )

    class_weights = calculate_class_weights(
        labels,
        device,
    )

    # Original notebook uses seed 42 for final training.

    set_seed(RANDOM_STATE)

    model, criterion, optimizer = initialize_model(
        STAGE_DIMENSIONS[stage],
        class_weights,
        device,
    )

    start_epoch = 0
    history = []

    if checkpoint is not None:

        model.load_state_dict(
            checkpoint["model_state"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state"]
        )

        restore_rng_state(
            checkpoint["rng_state"],
            device,
        )

        start_epoch = checkpoint["epoch"]

        history = checkpoint["history"]

        print(
            f"Resuming {stage}: "
            f"{start_epoch}/{epochs} epochs completed.",
            flush=True,
        )

    for epoch in range(
        start_epoch + 1,
        epochs + 1,
    ):

        loss = train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        history.append({
            "epoch": epoch,
            "training_loss": float(loss),
        })

        checkpoint = {
            "signature": signature,
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "rng_state": capture_rng_state(device),
            "history": history,
        }

        save_checkpoint(
            checkpoint,
            model_path,
        )

        print(
            f"{stage} | "
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Training loss={loss:.4f} | "
            "Checkpoint saved",
            flush=True,
        )

    save_preprocessor(
        preprocessor_path,
        imputer,
        scaler,
        signature,
    )

    print(
        f"Saved CNN model: {model_path}"
    )

    print(
        f"Saved preprocessor: {preprocessor_path}"
    )

    return model, imputer, scaler


def predict_cnn(
    model,
    waveforms,
    auxiliary,
    labels,
    device,
):
    """Generate class labels and softmax probabilities."""

    loader = create_data_loader(
        waveforms,
        auxiliary,
        labels,
        shuffle=False,
    )

    model.eval()

    probability_batches = []

    with torch.no_grad():

        for ecg, features, _ in loader:

            ecg = ecg.to(device)

            features = features.to(device)

            logits = model(
                ecg,
                features,
            )

            probabilities = torch.softmax(
                logits,
                dim=1,
            )

            probability_batches.append(
                probabilities.cpu().numpy()
            )

    probabilities = np.concatenate(
        probability_batches,
        axis=0,
    )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Invalid CNN probabilities."
        )

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-5,
    ):
        raise ValueError(
            "CNN probabilities do not sum to one."
        )

    prediction_indices = np.argmax(
        probabilities,
        axis=1,
    )

    predictions = np.asarray(
        CLASS_NAMES
    )[prediction_indices]

    return predictions, probabilities


def evaluate_stage(
    stage,
    train_data,
    test_data,
    results_dir,
    evaluation_dir,
    models_dir,
    train_hash,
    test_hash,
    device,
    resume,
):
    """Train and evaluate one final CNN feature stage."""

    summary, epochs = load_development_summary(
        results_dir,
        stage,
    )

    model_path = (
        models_dir
        / f"cnn_{stage}.pt"
    )

    preprocessor_path = (
        models_dir
        / f"cnn_{stage}_preprocessor.joblib"
    )

    print("\n" + "=" * 60)

    print("Model: CNN")
    print(f"Stage: {stage}")
    print(f"Final training epochs: {epochs}")

    print(
        "Development CV Macro F1: "
        f"{summary['mean_cv_macro_f1']:.4f}"
    )

    model, imputer, scaler = train_final_cnn(
        stage,
        train_data,
        epochs,
        device,
        model_path,
        preprocessor_path,
        train_hash,
        resume,
    )

    # Evaluate only after final training is completed.

    test_waveforms = test_data[
        "waveforms"
    ].astype(np.float32)

    test_auxiliary = load_auxiliary_features(
        test_data,
        stage,
    )

    test_auxiliary = transform_features(
        test_auxiliary,
        imputer,
        scaler,
    )

    test_labels = test_data["labels"]

    encoded_labels = encode_labels(
        test_labels
    )

    predictions, probabilities = predict_cnn(
        model,
        test_waveforms,
        test_auxiliary,
        encoded_labels,
        device,
    )

    metrics = calculate_metrics(
        test_labels,
        predictions,
    )

    metrics["model"] = "cnn"

    metrics["stage"] = stage

    metrics["parameters"] = json.loads(
        summary["parameters"]
    )

    metrics["train_heartbeats"] = len(train_data["labels"])

    metrics["test_heartbeats"] = len(test_labels)

    metrics["train_dataset_hash"] = train_hash

    metrics["test_dataset_hash"] = test_hash

    metrics["development_macro_f1"] = (
        summary["mean_cv_macro_f1"]
    )

    metrics["final_epochs"] = epochs

    metrics["device"] = str(device)

    predictions_path = (
        evaluation_dir
        / f"cnn_{stage}_predictions.csv"
    )

    metrics_path = (
        evaluation_dir
        / f"cnn_{stage}_metrics.json"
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
        "--resume",
        action="store_true",
    )

    args = parser.parse_args()

    device = select_device()

    print(f"Using device: {device}")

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

        train_records = set(
            train_data["record_ids"]
        )

        test_records = set(
            test_data["record_ids"]
        )

        if not train_records.isdisjoint(
            test_records
        ):
            raise ValueError(
                "Training and test recordings overlap."
            )

        for stage in stages:

            evaluate_stage(
                stage,
                train_data,
                test_data,
                results_dir,
                evaluation_dir,
                models_dir,
                train_hash,
                test_hash,
                device,
                args.resume,
            )


if __name__ == "__main__":
    main()