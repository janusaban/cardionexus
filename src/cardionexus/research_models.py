"""Reproduce the four-stage conventional ML research experiments."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from cardionexus.annotations import CLASS_NAMES
from cardionexus.research_folds import get_research_folds

RANDOM_STATE = 42


STAGE_ARRAYS = {
    "S1": None,
    "S2": "rr6",
    "S3": "context13",
    "S4": "engineered21",
}


PARAMETER_GRIDS = {
    "logistic": [
        {"C": value}
        for value in [0.01, 0.1, 1.0, 10.0]
    ],

    "random_forest": [
        {
            "max_depth": depth,
            "min_samples_leaf": leaf,
        }
        for depth in [None, 10, 20]
        for leaf in [1, 2]
    ],

    "xgboost": [
        {"alpha": alpha}
        for alpha in [0.85, 1.0, 1.15, 1.30]
    ],
}


CLASS_TO_INT = {
    label: index
    for index, label in enumerate(CLASS_NAMES)
}


def fit_model(
    family,
    params,
    features,
    labels,
    jobs=-1,
):
    """Fit a model using training-only preprocessing."""

    if family == "logistic":

        model = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=params["C"],
                    max_iter=3000,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                ),
            ),
        ])

        model.fit(features, labels)

    elif family == "random_forest":

        model = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=params["max_depth"],
                    min_samples_leaf=params[
                        "min_samples_leaf"
                    ],
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=jobs,
                ),
            ),
        ])

        model.fit(features, labels)

    elif family == "xgboost":

        encoded_labels = np.asarray([
            CLASS_TO_INT[label]
            for label in labels
        ])

        counts = np.bincount(
            encoded_labels,
            minlength=len(CLASS_NAMES),
        )

        if np.any(counts == 0):
            raise ValueError("Missing training class.")

        weights = (
            len(encoded_labels)
            / (len(CLASS_NAMES) * counts)
        ) ** params["alpha"]

        sample_weights = weights[encoded_labels]

        model = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=300,
                    max_depth=5,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    min_child_weight=2,
                    gamma=0.1,
                    tree_method="hist",
                    objective="multi:softprob",
                    num_class=len(CLASS_NAMES),
                    eval_metric="mlogloss",
                    random_state=RANDOM_STATE,
                    n_jobs=jobs,
                ),
            ),
        ])

        model.fit(
            features,
            encoded_labels,
            classifier__sample_weight=sample_weights,
        )

    else:
        raise ValueError("Unknown model family.")

    return model


def predict_labels(model, family, features):
    """Return predictions using the original class names."""

    predictions = model.predict(features)

    if family == "xgboost":

        predictions = np.asarray(CLASS_NAMES)[
            predictions.astype(int)
        ]

    return predictions


def evaluate_configuration(
    family,
    params,
    features,
    labels,
    folds,
    jobs,
):
    """Evaluate one hyperparameter configuration."""

    macro_f1_scores = []
    balanced_accuracy_scores = []

    for fold, (train_idx, valid_idx) in enumerate(
        folds,
        start=1,
    ):

        model = fit_model(
            family,
            params,
            features[train_idx],
            labels[train_idx],
            jobs,
        )

        predictions = predict_labels(
            model,
            family,
            features[valid_idx],
        )

        macro_f1 = f1_score(
            labels[valid_idx],
            predictions,
            labels=list(CLASS_NAMES),
            average="macro",
            zero_division=0,
        )

        balanced_accuracy = balanced_accuracy_score(
            labels[valid_idx],
            predictions,
        )

        macro_f1_scores.append(macro_f1)

        balanced_accuracy_scores.append(
            balanced_accuracy
        )

        print(
            f"Fold {fold}: "
            f"macro F1={macro_f1:.4f}, "
            f"balanced accuracy={balanced_accuracy:.4f}",
            flush=True,
        )

    return {
        "parameters": json.dumps(params),

        "mean_cv_macro_f1": float(
            np.mean(macro_f1_scores)
        ),

        "std_cv_macro_f1": float(
            np.std(macro_f1_scores)
        ),

        "mean_cv_balanced_accuracy": float(
            np.mean(balanced_accuracy_scores)
        ),

        "std_cv_balanced_accuracy": float(
            np.std(balanced_accuracy_scores)
        ),
    }


def run_stage(
    family,
    stage,
    features,
    labels,
    folds,
    output_dir,
    jobs,
    resume=False,
):
    """Search the hyperparameter grid with checkpoint recovery."""

    print(f"\nModel: {family}")
    print(f"Stage: {stage}")
    print(f"Input shape: {features.shape}")

    csv_path = output_dir / f"{family}_{stage}_cv.csv"

    best_path = output_dir / f"{family}_{stage}_best.json"

    fieldnames = [
        "parameters",
        "mean_cv_macro_f1",
        "std_cv_macro_f1",
        "mean_cv_balanced_accuracy",
        "std_cv_balanced_accuracy",
    ]

    def parameter_key(params):
        return json.dumps(params, sort_keys=True)

    grid = PARAMETER_GRIDS[family]

    grid_keys = [
        parameter_key(params)
        for params in grid
    ]

    completed = {}

    # Recover previously completed configurations.

    if resume and csv_path.exists():

        with csv_path.open("r", newline="") as file:

            reader = csv.DictReader(file)

            if reader.fieldnames != fieldnames:
                raise ValueError(
                    "Invalid checkpoint CSV format."
                )

            for row in reader:

                params = json.loads(row["parameters"])

                key = parameter_key(params)

                if key not in grid_keys:
                    raise ValueError(
                        "Unknown checkpoint configuration: "
                        f"{params}"
                    )

                if key in completed:
                    raise ValueError(
                        f"Duplicate configuration: {params}"
                    )

                for field in fieldnames[1:]:

                    row[field] = float(row[field])

                    if not np.isfinite(row[field]):
                        raise ValueError(
                            f"Invalid checkpoint score: {field}"
                        )

                completed[key] = row

        print(
            f"Resuming: {len(completed)}/{len(grid)} "
            "configurations already completed.",
            flush=True,
        )

    def save_checkpoint():
        """Atomically save completed configurations."""

        temporary_path = csv_path.with_suffix(".csv.tmp")

        with temporary_path.open("w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
            )

            writer.writeheader()

            for key in grid_keys:

                if key in completed:
                    writer.writerow(completed[key])

        temporary_path.replace(csv_path)

    # Remove outdated best results if the search is incomplete.

    if len(completed) < len(grid):
        best_path.unlink(missing_ok=True)

    save_checkpoint()

    # Evaluate only configurations that have not been completed.

    for params in grid:

        key = parameter_key(params)

        if key in completed:

            print(
                f"\nSkipping completed configuration: {params}",
                flush=True,
            )

            continue

        print(f"\nParameters: {params}", flush=True)

        result = evaluate_configuration(
            family,
            params,
            features,
            labels,
            folds,
            jobs,
        )

        completed[key] = result

        save_checkpoint()

        print(
            "Mean macro F1: "
            f"{result['mean_cv_macro_f1']:.4f}",
            flush=True,
        )

        print(
            f"Checkpoint saved: "
            f"{len(completed)}/{len(grid)}",
            flush=True,
        )

    # Preserve the original hyperparameter grid ordering.

    results = [
        completed[key]
        for key in grid_keys
    ]

    # Select the best configuration.

    best = max(
        results,
        key=lambda row: (
            row["mean_cv_macro_f1"],
            row["mean_cv_balanced_accuracy"],
        ),
    )

    temporary_best = best_path.with_suffix(".json.tmp")

    with temporary_best.open("w") as file:

        json.dump(
            best,
            file,
            indent=2,
        )

    temporary_best.replace(best_path)

    print("\nBest configuration:")
    print(json.dumps(best, indent=2))
    print(f"Saved results: {csv_path}")
    print(f"Saved best configuration: {best_path}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=list(PARAMETER_GRIDS),
        required=True,
    )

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
        "--jobs",
        type=int,
        default=-1,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from previously saved configurations.",
    )

    args = parser.parse_args()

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

    stages = (
        list(STAGE_ARRAYS)
        if args.stage == "all"
        else [args.stage]
    )

    with np.load(
        dataset_path,
        allow_pickle=False,
    ) as data:

        waveforms = data["waveforms"]
        labels = data["labels"]
        record_ids = data["record_ids"]

        folds = get_research_folds(
            record_ids,
            labels,
            args.protocol,
        )

        for stage in stages:

            auxiliary_key = STAGE_ARRAYS[stage]

            if auxiliary_key is None:

                features = waveforms

            else:

                features = np.column_stack([
                    waveforms,
                    data[auxiliary_key],
                ])

            run_stage(
                args.model,
                stage,
                features,
                labels,
                folds,
                output_dir,
                args.jobs,
                resume=args.resume,
            )


if __name__ == "__main__":
    main()