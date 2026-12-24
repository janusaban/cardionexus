"""Statistical analysis of held-out ECG classification results."""

import argparse
import csv
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
)

from cardionexus.annotations import CLASS_NAMES

MODELS = (
    "logistic",
    "random_forest",
    "xgboost",
    "cnn",
)

STAGES = (
    "S1",
    "S2",
    "S3",
    "S4",
)

CLASS_TO_INT = {
    label: index
    for index, label in enumerate(CLASS_NAMES)
}

NUM_CLASSES = len(CLASS_NAMES)

CONDITIONS = [
    (model, stage)
    for model in MODELS
    for stage in STAGES
]


def write_csv(path, rows):
    """Atomically save a statistical results table."""

    temporary_path = path.with_suffix(
        ".csv.tmp"
    )

    with temporary_path.open(
        "w",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)

    temporary_path.replace(path)


def load_predictions(path):
    """Load and validate per-heartbeat predictions."""

    beat_uids = []
    record_ids = []
    targets = []
    predictions = []
    probabilities = []

    with path.open("r", newline="") as file:

        reader = csv.DictReader(file)

        for index, row in enumerate(reader):

            if int(row["row_index"]) != index:
                raise ValueError(
                    f"Unexpected row ordering: {path}"
                )

            beat_uids.append(
                row["beat_uid"]
            )

            record_ids.append(
                row["record_id"]
            )

            targets.append(
                CLASS_TO_INT[row["y_true"]]
            )

            predictions.append(
                CLASS_TO_INT[row["y_pred"]]
            )

            probabilities.append([
                float(row[f"p_{label}"])
                for label in CLASS_NAMES
            ])

    beat_uids = np.asarray(beat_uids)
    record_ids = np.asarray(record_ids)

    targets = np.asarray(
        targets,
        dtype=np.int64,
    )

    predictions = np.asarray(
        predictions,
        dtype=np.int64,
    )

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if len(set(beat_uids)) != len(beat_uids):
        raise ValueError(
            "Duplicate heartbeat identifiers."
        )

    if probabilities.shape != (
        len(targets),
        NUM_CLASSES,
    ):
        raise ValueError(
            "Incorrect probability dimensions."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Non-finite probabilities found."
        )

    if np.any(probabilities < 0):
        raise ValueError(
            "Negative probabilities found."
        )

    if np.any(probabilities > 1):
        raise ValueError(
            "Probabilities greater than one found."
        )

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-5,
    ):
        raise ValueError(
            "Probability rows do not sum to one."
        )

    return {
        "beat_uids": beat_uids,
        "record_ids": record_ids,
        "targets": targets,
        "predictions": predictions,
        "probabilities": probabilities,
    }


def class_f1_from_matrix(matrix):
    """Calculate class-specific F1 from confusion matrices."""

    true_positives = np.diagonal(
        matrix,
        axis1=-2,
        axis2=-1,
    )

    true_support = matrix.sum(
        axis=-1
    )

    predicted_support = matrix.sum(
        axis=-2
    )

    denominator = (
        true_support
        + predicted_support
    )

    return np.divide(
        2.0 * true_positives,
        denominator,
        out=np.zeros_like(
            true_positives,
            dtype=np.float64,
        ),
        where=denominator != 0,
    )


def macro_f1_from_matrix(matrix):
    """Calculate macro F1 using the fixed four-class order."""

    return class_f1_from_matrix(
        matrix
    ).mean(axis=-1)


def record_confusion_matrices(
    targets,
    predictions,
    record_indices,
    num_records,
):
    """Construct one confusion matrix per ECG recording."""

    matrices = np.zeros(
        (
            num_records,
            NUM_CLASSES,
            NUM_CLASSES,
        ),
        dtype=np.int64,
    )

    np.add.at(
        matrices,
        (
            record_indices,
            targets,
            predictions,
        ),
        1,
    )

    return matrices


def calculate_bootstrap_scores(
    matrices,
    bootstrap_counts,
):
    """Calculate macro F1 for every recording-level resample."""

    flattened = matrices.reshape(
        len(matrices),
        -1,
    )

    bootstrap_matrices = (
        bootstrap_counts @ flattened
    ).reshape(
        len(bootstrap_counts),
        NUM_CLASSES,
        NUM_CLASSES,
    )

    return macro_f1_from_matrix(
        bootstrap_matrices
    )


def confidence_interval(values):
    """Calculate the 95% percentile bootstrap interval."""

    lower, upper = np.percentile(
        values,
        [2.5, 97.5],
    )

    return float(lower), float(upper)


def paired_contrast(
    new_condition,
    old_condition,
    point_scores,
    bootstrap_scores,
):
    """Compare two conditions using identical resamples."""

    differences = (
        bootstrap_scores[new_condition]
        - bootstrap_scores[old_condition]
    )

    lower, upper = confidence_interval(
        differences
    )

    return {
        "new_model": new_condition[0],
        "new_stage": new_condition[1],
        "old_model": old_condition[0],
        "old_stage": old_condition[1],

        "difference": float(
            point_scores[new_condition]
            - point_scores[old_condition]
        ),

        "ci_low": lower,
        "ci_high": upper,

        "positive_fraction": float(
            np.mean(differences > 0)
        ),

        "excludes_zero": bool(
            lower > 0 or upper < 0
        ),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--protocol",
        choices=["benchmark", "patient"],
        default="benchmark",
    )

    parser.add_argument(
        "--resamples",
        type=int,
        default=5000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    if args.resamples < 1:
        raise ValueError(
            "Number of resamples must be positive."
        )

    results_dir = (
        Path("results/research")
        / args.protocol
    )

    heldout_dir = (
        results_dir / "heldout"
    )

    output_dir = (
        results_dir / "statistics"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Verify all required model-stage outputs exist.

    for model, stage in CONDITIONS:

        for suffix in [
            "predictions.csv",
            "metrics.json",
        ]:

            path = (
                heldout_dir
                / f"{model}_{stage}_{suffix}"
            )

            if not path.exists():
                raise FileNotFoundError(path)

    reference = None

    bootstrap_counts = None

    record_ids = None

    record_indices = None

    point_scores = {}
    bootstrap_scores = {}

    pr_curves = {}
    default_recalls = {}
    average_precisions = {}

    model_rows = []
    class_rows = []
    record_rows = []
    sensitivity_rows = []

    # Analyze all 16 model-stage conditions.

    for model, stage in CONDITIONS:

        condition = (
            model,
            stage,
        )

        print(
            f"Analyzing {model} {stage}...",
            flush=True,
        )

        data = load_predictions(
            heldout_dir
            / f"{model}_{stage}_predictions.csv"
        )

        with (
            heldout_dir
            / f"{model}_{stage}_metrics.json"
        ).open("r") as file:

            metrics = json.load(file)

        if metrics["class_names"] != list(
            CLASS_NAMES
        ):
            raise ValueError(
                "Inconsistent class ordering."
            )

        # Establish the common evaluation population.

        if reference is None:

            reference = {
                "beat_uids": data["beat_uids"],
                "record_ids": data["record_ids"],
                "targets": data["targets"],
                "dataset_hash": metrics[
                    "test_dataset_hash"
                ],
            }

            (
                record_ids,
                record_indices,
            ) = np.unique(
                data["record_ids"],
                return_inverse=True,
            )

            num_records = len(record_ids)

            rng = np.random.default_rng(
                args.seed
            )

            # Each row contains the number of times
            # each whole recording is sampled.

            bootstrap_counts = rng.multinomial(
                num_records,
                np.full(
                    num_records,
                    1.0 / num_records,
                ),
                size=args.resamples,
            )

            print(
                f"Evaluation recordings: {num_records}"
            )

            print(
                f"Evaluation heartbeats: "
                f"{len(data['targets']):,}"
            )

            print(
                f"Paired bootstrap resamples: "
                f"{args.resamples:,}"
            )

        else:

            for key in [
                "beat_uids",
                "record_ids",
                "targets",
            ]:

                if not np.array_equal(
                    reference[key],
                    data[key],
                ):
                    raise ValueError(
                        f"Misaligned predictions: "
                        f"{model} {stage}, {key}"
                    )

            if (
                metrics["test_dataset_hash"]
                != reference["dataset_hash"]
            ):
                raise ValueError(
                    "Inconsistent evaluation dataset."
                )

        matrices = record_confusion_matrices(
            data["targets"],
            data["predictions"],
            record_indices,
            len(record_ids),
        )

        full_matrix = matrices.sum(
            axis=0
        )

        if not np.array_equal(
            full_matrix,
            np.asarray(
                metrics["confusion_matrix"]
            ),
        ):
            raise ValueError(
                f"Confusion matrix mismatch: {condition}"
            )

        point_f1 = float(
            macro_f1_from_matrix(
                full_matrix
            )
        )

        if not np.isclose(
            point_f1,
            metrics["macro_f1"],
        ):
            raise ValueError(
                f"Macro F1 mismatch: {condition}"
            )

        scores = calculate_bootstrap_scores(
            matrices,
            bootstrap_counts,
        )

        point_scores[condition] = point_f1

        bootstrap_scores[condition] = scores

        lower, upper = confidence_interval(
            scores
        )

        model_rows.append({
            "model": model,
            "stage": stage,
            "macro_f1": point_f1,
            "macro_f1_ci_low": lower,
            "macro_f1_ci_high": upper,
            "balanced_accuracy": metrics[
                "balanced_accuracy"
            ],
            "macro_precision": metrics[
                "macro_precision"
            ],
            "accuracy": metrics["accuracy"],
            "weighted_f1": metrics[
                "weighted_f1"
            ],
            "mcc": metrics["mcc"],
        })

        # Per-class metrics and precision-recall curves.

        for class_index, label in enumerate(
            CLASS_NAMES
        ):

            binary_targets = (
                data["targets"] == class_index
            ).astype(np.int64)

            probabilities = data[
                "probabilities"
            ][:, class_index]

            precision, recall, thresholds = (
                precision_recall_curve(
                    binary_targets,
                    probabilities,
                )
            )

            ap = float(
                average_precision_score(
                    binary_targets,
                    probabilities,
                )
            )

            key = (
                model,
                stage,
                label,
            )

            pr_curves[key] = (
                precision,
                recall,
                thresholds,
            )

            average_precisions[key] = ap

            report = metrics[
                "classification_report"
            ][label]

            default_recalls[key] = float(
                report["recall"]
            )

            class_rows.append({
                "model": model,
                "stage": stage,
                "class": label,
                "precision": report[
                    "precision"
                ],
                "recall": report["recall"],
                "f1": report["f1-score"],
                "support": int(
                    report["support"]
                ),
                "average_precision": ap,
            })

        # Record-level class results.

        for record_index, record_id in enumerate(
            record_ids
        ):

            matrix = matrices[
                record_index
            ]

            for class_index, label in enumerate(
                CLASS_NAMES
            ):

                tp = int(
                    matrix[
                        class_index,
                        class_index,
                    ]
                )

                actual = int(
                    matrix[class_index, :].sum()
                )

                predicted = int(
                    matrix[:, class_index].sum()
                )

                record_rows.append({
                    "model": model,
                    "stage": stage,
                    "record_id": str(record_id),
                    "class": label,
                    "actual_beats": actual,
                    "true_positives": tp,
                    "false_positives": predicted - tp,
                    "false_negatives": actual - tp,
                })

            # Leave-one-recording-out sensitivity.

            reduced_matrix = (
                full_matrix - matrix
            )

            reduced_f1 = class_f1_from_matrix(
                reduced_matrix
            )

            sensitivity_rows.append({
                "model": model,
                "stage": stage,
                "excluded_record": str(record_id),
                "macro_f1": float(
                    reduced_f1.mean()
                ),
                **{
                    f"f1_{label}": float(value)
                    for label, value in zip(
                        CLASS_NAMES,
                        reduced_f1,
                    )
                },
            })

        print(
            f"Macro F1: {point_f1:.4f} | "
            f"95% CI [{lower:.4f}, {upper:.4f}]",
            flush=True,
        )

    # Paired contrasts between consecutive stages.

    contrast_rows = []

    for model in MODELS:

        for old_stage, new_stage in pairwise(STAGES):

            contrast_rows.append(
                paired_contrast(
                    (model, new_stage),
                    (model, old_stage),
                    point_scores,
                    bootstrap_scores,
                )
            )

    # Final-stage comparisons from the article.

    for new_model, old_model in [
        ("xgboost", "cnn"),
        ("xgboost", "random_forest"),
        ("cnn", "random_forest"),
    ]:

        contrast_rows.append(
            paired_contrast(
                (new_model, "S4"),
                (old_model, "S4"),
                point_scores,
                bootstrap_scores,
            )
        )

    # Matched-recall analysis for minority classes.

    matched_recall_rows = []

    for label in ["S", "F"]:

        for reference_model in [
            "xgboost",
            "cnn",
        ]:

            reference_recall = default_recalls[
                (
                    reference_model,
                    "S4",
                    label,
                )
            ]

            for model in MODELS:

                key = (
                    model,
                    "S4",
                    label,
                )

                precision, recall, _ = (
                    pr_curves[key]
                )

                attainable = precision[
                    recall >= reference_recall
                ]

                matched_precision = (
                    float(attainable.max())
                    if len(attainable)
                    else 0.0
                )

                matched_recall_rows.append({
                    "class": label,
                    "model": model,
                    "reference_model": reference_model,
                    "reference_recall": reference_recall,
                    "precision_at_matched_recall": (
                        matched_precision
                    ),
                    "average_precision": (
                        average_precisions[key]
                    ),
                })

    # Save all statistical tables.

    tables = {
        "model_summary.csv": model_rows,
        "class_metrics.csv": class_rows,
        "paired_contrasts.csv": contrast_rows,
        "matched_recall.csv": matched_recall_rows,
        "record_class_metrics.csv": record_rows,
        "leave_one_record_out.csv": sensitivity_rows,
    }

    for filename, rows in tables.items():

        path = output_dir / filename

        write_csv(path, rows)

        print(f"Saved: {path}")

    # Save the underlying precision-recall curves.

    curve_arrays = {}

    for (
        model,
        stage,
        label,
    ), (
        precision,
        recall,
        thresholds,
    ) in pr_curves.items():

        prefix = (
            f"{model}_{stage}_{label}"
        )

        curve_arrays[
            f"{prefix}_precision"
        ] = precision

        curve_arrays[
            f"{prefix}_recall"
        ] = recall

        curve_arrays[
            f"{prefix}_thresholds"
        ] = thresholds

    np.savez_compressed(
        output_dir / "pr_curves.npz",
        **curve_arrays,
    )

    # Save the shared bootstrap samples for reproducibility.

    np.savez_compressed(
        output_dir / "bootstrap_samples.npz",
        record_ids=record_ids,
        bootstrap_counts=bootstrap_counts,
        conditions=np.asarray([
            f"{model}_{stage}"
            for model, stage in CONDITIONS
        ]),
        macro_f1_scores=np.column_stack([
            bootstrap_scores[condition]
            for condition in CONDITIONS
        ]),
        seed=args.seed,
        resamples=args.resamples,
    )

    metadata = {
        "protocol": args.protocol,
        "seed": args.seed,
        "resamples": args.resamples,
        "num_records": len(record_ids),
        "num_conditions": len(CONDITIONS),
        "confidence_level": 0.95,
        "method": "paired_record_level_percentile_bootstrap",
    }

    with (
        output_dir / "bootstrap_config.json"
    ).open("w") as file:

        json.dump(
            metadata,
            file,
            indent=2,
        )

    print(
        "\nAll statistical analyses completed."
    )


if __name__ == "__main__":
    main()