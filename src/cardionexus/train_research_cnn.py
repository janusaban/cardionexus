"""Train the research CNN with epoch-level checkpoint recovery."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
)

from cardionexus.annotations import CLASS_NAMES
from cardionexus.research_cnn import (
    BATCH_SIZE,
    CLASS_TO_INT,
    LEARNING_RATE,
    NUM_EPOCHS,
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
from cardionexus.research_folds import get_research_folds

STAGE_ARRAYS = {
    "S1": None,
    "S2": "rr6",
    "S3": "context13",
    "S4": "engineered21",
}


def capture_rng_state(device):
    """Capture PyTorch random-number-generator states."""

    state = {
        "cpu": torch.get_rng_state(),
    }

    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state_all()

    elif device.type == "mps":
        state["mps"] = torch.mps.get_rng_state()

    return state


def restore_rng_state(state, device):
    """Restore random states after loading a checkpoint."""

    torch.set_rng_state(state["cpu"])

    if device.type == "cuda":
        torch.cuda.set_rng_state_all(state["cuda"])

    elif device.type == "mps":
        torch.mps.set_rng_state(state["mps"])


def save_checkpoint(checkpoint, path):
    """Atomically save a training checkpoint."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(".pt.tmp")

    torch.save(
        checkpoint,
        temporary_path,
    )

    temporary_path.replace(path)


def file_fingerprint(path):
    """Calculate a dataset fingerprint."""

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def fold_fingerprint(train_idx, valid_idx):
    """Identify the exact train-validation split."""

    digest = hashlib.sha256()

    digest.update(
        np.asarray(train_idx, dtype=np.int64).tobytes()
    )

    digest.update(b"|")

    digest.update(
        np.asarray(valid_idx, dtype=np.int64).tobytes()
    )

    return digest.hexdigest()


def train_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
):
    """Train the model for one epoch."""

    model.train()

    total_loss = 0.0

    for ecg, auxiliary, labels in loader:

        ecg = ecg.to(device)
        auxiliary = auxiliary.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        logits = model(
            ecg,
            auxiliary,
        )

        loss = criterion(
            logits,
            labels,
        )

        loss.backward()

        optimizer.step()

        total_loss += (
            loss.item() * ecg.size(0)
        )

    return total_loss / len(loader.dataset)


def evaluate_epoch(model, loader, device):
    """Evaluate one epoch on validation records."""

    model.eval()

    predictions = []
    targets = []

    with torch.no_grad():

        for ecg, auxiliary, labels in loader:

            ecg = ecg.to(device)
            auxiliary = auxiliary.to(device)

            logits = model(
                ecg,
                auxiliary,
            )

            predicted = torch.argmax(
                logits,
                dim=1,
            )

            predictions.extend(
                predicted.cpu().numpy()
            )

            targets.extend(
                labels.numpy()
            )

    predictions = np.asarray(
        predictions,
        dtype=np.int64,
    )

    targets = np.asarray(
        targets,
        dtype=np.int64,
    )

    macro_f1 = f1_score(
        targets,
        predictions,
        labels=np.arange(len(CLASS_NAMES)),
        average="macro",
        zero_division=0,
    )

    balanced_accuracy = balanced_accuracy_score(
        targets,
        predictions,
    )

    return (
        float(macro_f1),
        float(balanced_accuracy),
        predictions,
    )


def train_fold(
    stage,
    fold_number,
    waveforms,
    auxiliary,
    labels,
    train_idx,
    valid_idx,
    device,
    checkpoint_path,
    dataset_hash,
    resume,
):
    """Train or resume one CNN cross-validation fold."""

    signature = {
        "stage": stage,
        "fold": fold_number,
        "dataset_hash": dataset_hash,
        "fold_hash": fold_fingerprint(
            train_idx,
            valid_idx,
        ),
        "device": str(device),
        "torch_version": str(torch.__version__),
        "seed": RANDOM_STATE + fold_number,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "num_epochs": NUM_EPOCHS,
        "auxiliary_features": STAGE_DIMENSIONS[stage],
        "class_names": list(CLASS_NAMES),
    }

    checkpoint = None

    if checkpoint_path.exists():

        if not resume:
            raise FileExistsError(
                f"Checkpoint exists: {checkpoint_path}. "
                "Use --resume to continue."
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        if checkpoint["signature"] != signature:
            raise ValueError(
                "Checkpoint does not match the current experiment."
            )

        if checkpoint["epoch"] == NUM_EPOCHS:

            print(
                f"{stage} | Fold {fold_number}: "
                "Already completed.",
                flush=True,
            )

            return checkpoint

    # Fit preprocessing on training records only.

    imputer, scaler = fit_feature_preprocessor(
        auxiliary[train_idx]
    )

    aux_train = transform_features(
        auxiliary[train_idx],
        imputer,
        scaler,
    )

    aux_valid = transform_features(
        auxiliary[valid_idx],
        imputer,
        scaler,
    )

    train_loader = create_data_loader(
        waveforms[train_idx],
        aux_train,
        labels[train_idx],
        shuffle=True,
    )

    valid_loader = create_data_loader(
        waveforms[valid_idx],
        aux_valid,
        labels[valid_idx],
        shuffle=False,
    )

    class_weights = calculate_class_weights(
        labels[train_idx],
        device,
    )

    set_seed(
        RANDOM_STATE + fold_number
    )

    model, criterion, optimizer = initialize_model(
        STAGE_DIMENSIONS[stage],
        class_weights,
        device,
    )

    start_epoch = 0

    history = []

    best = None

    if checkpoint is not None:

        model.load_state_dict(
            checkpoint["model_state"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state"]
        )

        history = checkpoint["history"]

        best = checkpoint["best"]

        start_epoch = checkpoint["epoch"]

        restore_rng_state(
            checkpoint["rng_state"],
            device,
        )

        print(
            f"{stage} | Fold {fold_number}: "
            f"Resuming from epoch {start_epoch + 1}.",
            flush=True,
        )

    # Train the remaining epochs.

    for epoch in range(
        start_epoch + 1,
        NUM_EPOCHS + 1,
    ):

        loss = train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        macro_f1, balanced_acc, predictions = evaluate_epoch(
            model,
            valid_loader,
            device,
        )

        epoch_result = {
            "stage": stage,
            "fold": fold_number,
            "epoch": epoch,
            "training_loss": float(loss),
            "validation_macro_f1": macro_f1,
            "validation_balanced_accuracy": balanced_acc,
        }

        history.append(epoch_result)

        is_better = (
            best is None
            or macro_f1 > best["macro_f1"]
            or (
                np.isclose(
                    macro_f1,
                    best["macro_f1"],
                )
                and balanced_acc > best["balanced_accuracy"]
            )
        )

        if is_better:

            best = {
                "epoch": epoch,
                "macro_f1": macro_f1,
                "balanced_accuracy": balanced_acc,
                "predictions": torch.tensor(
                    predictions,
                    dtype=torch.long,
                ),
                "model_state": {
                    name: value.detach().cpu().clone()
                    for name, value
                    in model.state_dict().items()
                },
            }

        checkpoint = {
            "signature": signature,
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "rng_state": capture_rng_state(device),
            "history": history,
            "best": best,
        }

        save_checkpoint(
            checkpoint,
            checkpoint_path,
        )

        print(
            f"{stage} | "
            f"Fold {fold_number} | "
            f"Epoch {epoch:02d}/{NUM_EPOCHS} | "
            f"Loss={loss:.4f} | "
            f"Macro F1={macro_f1:.4f} | "
            f"Balanced accuracy={balanced_acc:.4f} | "
            "Checkpoint saved",
            flush=True,
        )

    return checkpoint


def write_csv(path, rows):
    """Atomically write experiment results."""

    temporary_path = path.with_suffix(".csv.tmp")

    with temporary_path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()

        writer.writerows(rows)

    temporary_path.replace(path)


def run_stage(
    stage,
    waveforms,
    auxiliary,
    labels,
    record_ids,
    folds,
    device,
    output_dir,
    dataset_hash,
    resume,
):
    """Run grouped cross-validation for one feature stage."""

    fold_results = []
    epoch_history = []

    oof_predictions = np.full(
        len(labels),
        -1,
        dtype=np.int64,
    )

    for fold_number, (
        train_idx,
        valid_idx,
    ) in enumerate(folds, start=1):

        checkpoint_path = (
            output_dir
            / "cnn_checkpoints"
            / stage
            / f"fold_{fold_number}.pt"
        )

        checkpoint = train_fold(
            stage,
            fold_number,
            waveforms,
            auxiliary,
            labels,
            train_idx,
            valid_idx,
            device,
            checkpoint_path,
            dataset_hash,
            resume,
        )

        best = checkpoint["best"]

        oof_predictions[valid_idx] = (
            best["predictions"].numpy()
        )

        epoch_history.extend(
            checkpoint["history"]
        )

        fold_results.append({
            "stage": stage,
            "fold": fold_number,
            "auxiliary_features": STAGE_DIMENSIONS[stage],
            "best_epoch": best["epoch"],
            "validation_macro_f1": best["macro_f1"],
            "validation_balanced_accuracy": (
                best["balanced_accuracy"]
            ),
            "n_train_beats": len(train_idx),
            "n_val_beats": len(valid_idx),
            "n_train_records": len(
                np.unique(record_ids[train_idx])
            ),
            "n_val_records": len(
                np.unique(record_ids[valid_idx])
            ),
        })

        print(
            f"\nFold {fold_number} completed: "
            f"Best epoch={best['epoch']}, "
            f"Macro F1={best['macro_f1']:.4f}",
            flush=True,
        )

        write_csv(
            output_dir / f"cnn_{stage}_cv.csv",
            fold_results,
        )

        write_csv(
            output_dir / f"cnn_{stage}_history.csv",
            epoch_history,
        )

    if np.any(oof_predictions < 0):
        raise ValueError(
            "Incomplete out-of-fold predictions."
        )

    f1_scores = [
        row["validation_macro_f1"]
        for row in fold_results
    ]

    balanced_scores = [
        row["validation_balanced_accuracy"]
        for row in fold_results
    ]

    final_epochs = max(
        int(np.median([
            row["best_epoch"]
            for row in fold_results
        ])),
        1,
    )

    summary = {
        "model": "cnn",
        "stage": stage,
        "auxiliary_features": STAGE_DIMENSIONS[stage],
        "parameters": json.dumps({
            "epochs": final_epochs,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
        }),
        "mean_cv_macro_f1": float(
            np.mean(f1_scores)
        ),
        "std_cv_macro_f1": float(
            np.std(f1_scores)
        ),
        "mean_cv_balanced_accuracy": float(
            np.mean(balanced_scores)
        ),
        "std_cv_balanced_accuracy": float(
            np.std(balanced_scores)
        ),
        "pooled_oof_macro_f1": float(
            f1_score(
                labels,
                oof_predictions,
                labels=np.arange(len(CLASS_NAMES)),
                average="macro",
                zero_division=0,
            )
        ),
        "pooled_oof_balanced_accuracy": float(
            balanced_accuracy_score(
                labels,
                oof_predictions,
            )
        ),
        "pooled_oof_mcc": float(
            matthews_corrcoef(
                labels,
                oof_predictions,
            )
        ),
        "final_epochs": final_epochs,
    }

    best_path = output_dir / f"cnn_{stage}_best.json"

    temporary_path = best_path.with_suffix(".json.tmp")

    with temporary_path.open("w") as file:
        json.dump(summary, file, indent=2)

    temporary_path.replace(best_path)

    print("\nStage summary:")
    print(json.dumps(summary, indent=2))

    print(f"\nSaved results: {best_path}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=["S1", "S2", "S3", "S4", "all"],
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

    dataset_name = (
        "benchmark_ds1"
        if args.protocol == "benchmark"
        else "patient_train"
    )

    dataset_path = (
        Path("data/processed/research")
        / f"{dataset_name}.npz"
    )

    output_dir = (
        Path("results/research")
        / args.protocol
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset_hash = file_fingerprint(dataset_path)

    stages = (
        list(STAGE_ARRAYS)
        if args.stage == "all"
        else [args.stage]
    )

    with np.load(
        dataset_path,
        allow_pickle=False,
    ) as data:

        waveforms = data["waveforms"].astype(
            np.float32
        )

        original_labels = data["labels"]

        record_ids = data["record_ids"]

        labels = np.asarray(
            [
                CLASS_TO_INT[label]
                for label in original_labels
            ],
            dtype=np.int64,
        )

        folds = list(
            get_research_folds(
                record_ids,
                original_labels,
                args.protocol,
            )
        )

        for stage in stages:

            auxiliary_key = STAGE_ARRAYS[stage]

            if auxiliary_key is None:

                auxiliary = np.empty(
                    (len(labels), 0),
                    dtype=np.float32,
                )

            else:

                auxiliary = data[
                    auxiliary_key
                ].astype(np.float32)

            if auxiliary.shape != (
                len(labels),
                STAGE_DIMENSIONS[stage],
            ):
                raise ValueError(
                    f"Invalid auxiliary dimensions for {stage}."
                )

            print(f"\nCNN stage: {stage}")
            print(f"Waveforms: {waveforms.shape}")
            print(f"Auxiliary: {auxiliary.shape}")

            run_stage(
                stage,
                waveforms,
                auxiliary,
                labels,
                record_ids,
                folds,
                device,
                output_dir,
                dataset_hash,
                args.resume,
            )


if __name__ == "__main__":
    main()