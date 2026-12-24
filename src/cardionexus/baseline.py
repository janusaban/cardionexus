"""Baseline machine learning models for ECG classification."""

from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cardionexus.annotations import CLASS_NAMES

RANDOM_STATE = 42
N_SPLITS = 5


def make_logistic_model():
    """Create a class-balanced logistic regression pipeline."""

    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        )),
    ])


def evaluate_model(
    name,
    model,
    features,
    labels,
    groups,
    splits,
):
    """Evaluate a model using patient-grouped cross-validation."""

    predictions = np.empty_like(labels)
    fold_scores = []

    print(f"\nModel: {name}")

    for fold, (train_idx, valid_idx) in enumerate(
        splits, start=1
    ):
        train_groups = set(groups[train_idx])
        valid_groups = set(groups[valid_idx])

        assert train_groups.isdisjoint(valid_groups)

        estimator = clone(model)

        estimator.fit(
            features[train_idx],
            labels[train_idx],
        )

        fold_predictions = estimator.predict(
            features[valid_idx]
        )

        predictions[valid_idx] = fold_predictions

        score = f1_score(
            labels[valid_idx],
            fold_predictions,
            labels=list(CLASS_NAMES),
            average="macro",
            zero_division=0,
        )

        fold_scores.append(score)

        print(f"Fold {fold} macro F1: {score:.4f}")

    print(
        f"Mean macro F1: "
        f"{np.mean(fold_scores):.4f}"
        f" +/- {np.std(fold_scores):.4f}"
    )

    print(
        f"Accuracy: "
        f"{accuracy_score(labels, predictions):.4f}"
    )

    print(
        f"Balanced accuracy: "
        f"{balanced_accuracy_score(labels, predictions):.4f}"
    )

    print(
        f"Pooled macro F1: "
        f"{f1_score(labels, predictions, average='macro'):.4f}"
    )

    print(classification_report(
        labels,
        predictions,
        labels=list(CLASS_NAMES),
        zero_division=0,
        digits=4,
    ))


def main():
    dataset_path = Path(
        "data/processed/patient_train.npz"
    )

    with np.load(dataset_path, allow_pickle=False) as data:
        waveforms = data["waveforms"]
        rr_features = data["rr_features"]
        labels = data["labels"]
        groups = data["record_ids"]

    combined_features = np.concatenate(
        [waveforms, rr_features],
        axis=1,
    )

    print(f"Heartbeats: {len(labels):,}")
    print(f"Records: {len(np.unique(groups))}")
    print(f"Combined features: {combined_features.shape}")

    cross_validator = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    splits = list(cross_validator.split(
        combined_features,
        labels,
        groups,
    ))

    for fold, (train_idx, valid_idx) in enumerate(
        splits, start=1
    ):
        print(
            f"Fold {fold}: "
            f"{len(train_idx):,} training beats, "
            f"{len(valid_idx):,} validation beats"
        )

    models = [
        (
            "Majority-class baseline",
            DummyClassifier(strategy="most_frequent"),
            rr_features,
        ),
        (
            "Logistic Regression - RR features",
            make_logistic_model(),
            rr_features,
        ),
        (
            "Logistic Regression - waveform + RR",
            make_logistic_model(),
            combined_features,
        ),
    ]

    for name, model, features in models:
        evaluate_model(
            name,
            model,
            features,
            labels,
            groups,
            splits,
        )


if __name__ == "__main__":
    main()