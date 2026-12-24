"""Inference engine for trained CardioNexus research models."""

import argparse
import csv
from pathlib import Path

import joblib
import numpy as np

from cardionexus.annotations import CLASS_NAMES

MODELS = (
    "logistic",
    "random_forest",
    "xgboost",
    "cnn",
)

STAGE_ARRAYS = {
    "S1": None,
    "S2": "rr6",
    "S3": "context13",
    "S4": "engineered21",
}

STAGE_DIMENSIONS = {
    "S1": 0,
    "S2": 6,
    "S3": 13,
    "S4": 21,
}


class CardioNexusInference:
    """Load a trained model and classify ECG heartbeats."""

    def __init__(
        self,
        family: str,
        stage: str,
        protocol: str = "benchmark",
        device: str = "auto",
        model_root: Path = Path("models/research"),
    ):
        if family not in MODELS:
            raise ValueError("Unknown model family.")

        if stage not in STAGE_ARRAYS:
            raise ValueError("Unknown feature stage.")

        if protocol not in ("benchmark", "patient"):
            raise ValueError("Unknown evaluation protocol.")

        self.family = family
        self.stage = stage
        self.protocol = protocol

        self.num_aux_features = STAGE_DIMENSIONS[stage]

        self.model_dir = Path(model_root) / protocol

        self.model = None
        self.imputer = None
        self.scaler = None
        self.device = None

        if family == "cnn":
            self._load_cnn(device)
        else:
            self._load_conventional_model()

    def _load_conventional_model(self):
        """Load a previously trained conventional model."""

        path = self.model_dir / (
            f"{self.family}_{self.stage}.joblib"
        )

        if not path.is_file():
            raise FileNotFoundError(path)

        artifact = joblib.load(path)

        self.model = artifact["model"]

    def _load_cnn(self, device):
        """Restore the CNN and its fitted preprocessing."""

        import torch

        from cardionexus.research_cnn import (
            ECGFeatureFusionCNN,
            select_device,
        )

        if device == "auto":
            self.device = select_device()
        else:
            self.device = torch.device(device)

        checkpoint_path = self.model_dir / (
            f"cnn_{self.stage}.pt"
        )

        preprocessor_path = self.model_dir / (
            f"cnn_{self.stage}_preprocessor.joblib"
        )

        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)

        if not preprocessor_path.is_file():
            raise FileNotFoundError(preprocessor_path)

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        preprocessor = joblib.load(
            preprocessor_path
        )

        if checkpoint["signature"] != preprocessor["signature"]:
            raise ValueError(
                "CNN checkpoint and preprocessor mismatch."
            )

        self.imputer = preprocessor["imputer"]
        self.scaler = preprocessor["scaler"]

        self.model = ECGFeatureFusionCNN(
            num_aux_features=self.num_aux_features,
            num_classes=len(CLASS_NAMES),
        )

        self.model.load_state_dict(
            checkpoint["model_state"]
        )

        self.model.to(self.device)
        self.model.eval()

    def _validate_inputs(
        self,
        waveforms,
        auxiliary_features,
    ):
        """Validate waveform and feature dimensions."""

        waveforms = np.asarray(waveforms)

        if (
            waveforms.ndim != 2
            or waveforms.shape[1] != 255
        ):
            raise ValueError(
                "Waveforms must have shape (n, 255)."
            )

        if not np.isfinite(waveforms).all():
            raise ValueError(
                "Waveforms contain invalid values."
            )

        if auxiliary_features is None:
            auxiliary_features = np.empty(
                (len(waveforms), 0),
                dtype=np.float32,
            )

        auxiliary_features = np.asarray(
            auxiliary_features
        )

        expected_shape = (
            len(waveforms),
            self.num_aux_features,
        )

        if auxiliary_features.shape != expected_shape:
            raise ValueError(
                f"Expected auxiliary feature shape "
                f"{expected_shape}, received "
                f"{auxiliary_features.shape}."
            )

        if np.isinf(auxiliary_features).any():
            raise ValueError(
                "Auxiliary features contain infinity."
            )

        return waveforms, auxiliary_features

    def _predict_conventional(
        self,
        waveforms,
        auxiliary_features,
    ):
        """Predict using a conventional ML pipeline."""

        features = np.column_stack([
            waveforms,
            auxiliary_features,
        ])

        predictions = self.model.predict(features)

        probabilities = self.model.predict_proba(
            features
        )

        if self.family == "xgboost":

            predictions = np.asarray(CLASS_NAMES)[
                predictions.astype(int)
            ]

            model_classes = [
                CLASS_NAMES[int(label)]
                for label in self.model.classes_
            ]

        else:
            model_classes = list(
                self.model.classes_
            )

        class_order = [
            model_classes.index(label)
            for label in CLASS_NAMES
        ]

        probabilities = probabilities[
            :, class_order
        ]

        return predictions, probabilities

    def _predict_cnn(
        self,
        waveforms,
        auxiliary_features,
    ):
        """Predict using the feature-fusion CNN."""

        import torch

        from cardionexus.research_cnn import (
            transform_features,
        )

        auxiliary_features = transform_features(
            auxiliary_features,
            self.imputer,
            self.scaler,
        )

        probability_batches = []

        batch_size = 256

        with torch.inference_mode():

            for start in range(
                0,
                len(waveforms),
                batch_size,
            ):

                end = start + batch_size

                ecg = torch.tensor(
                    waveforms[start:end, None, :],
                    dtype=torch.float32,
                    device=self.device,
                )

                auxiliary = torch.tensor(
                    auxiliary_features[start:end],
                    dtype=torch.float32,
                    device=self.device,
                )

                logits = self.model(
                    ecg,
                    auxiliary,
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

        predictions = np.asarray(CLASS_NAMES)[
            probabilities.argmax(axis=1)
        ]

        return predictions, probabilities

    def predict(
        self,
        waveforms,
        auxiliary_features=None,
    ):
        """Return heartbeat predictions and class probabilities."""

        waveforms, auxiliary_features = (
            self._validate_inputs(
                waveforms,
                auxiliary_features,
            )
        )

        if len(waveforms) == 0:

            return {
                "predictions": np.empty(
                    0, dtype="<U1"
                ),
                "probabilities": np.empty(
                    (0, len(CLASS_NAMES))
                ),
                "class_names": CLASS_NAMES,
            }

        if self.family == "cnn":

            predictions, probabilities = (
                self._predict_cnn(
                    waveforms,
                    auxiliary_features,
                )
            )

        else:

            predictions, probabilities = (
                self._predict_conventional(
                    waveforms,
                    auxiliary_features,
                )
            )

        if not np.isfinite(probabilities).all():
            raise ValueError(
                "Model returned invalid probabilities."
            )

        if not np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-5,
        ):
            raise ValueError(
                "Invalid probability distribution."
            )

        return {
            "predictions": predictions,
            "probabilities": probabilities,
            "class_names": CLASS_NAMES,
        }


def verify_saved_predictions(
    family,
    stage,
    protocol,
    result,
    beat_uids,
    labels,
):
    """Compare reloaded model outputs with saved predictions."""

    prediction_path = (
        Path("results/research")
        / protocol
        / "heldout"
        / f"{family}_{stage}_predictions.csv"
    )

    with prediction_path.open(newline="") as file:

        reader = csv.DictReader(file)

        rows = []

        for index, row in enumerate(reader):

            if index >= len(labels):
                break

            if int(row["row_index"]) != index:
                raise ValueError(
                    "Prediction row index mismatch."
                )

            if row["beat_uid"] != str(beat_uids[index]):
                raise ValueError(
                    "Heartbeat identifier mismatch."
                )

            if row["y_true"] != str(labels[index]):
                raise ValueError(
                    "Reference label mismatch."
                )

            rows.append(row)

    if len(rows) != len(labels):
        raise ValueError(
            "Incomplete saved predictions."
        )

    saved_predictions = np.asarray([
        row["y_pred"]
        for row in rows
    ])

    saved_probabilities = np.asarray([
        [
            float(row[f"p_{label}"])
            for label in CLASS_NAMES
        ]
        for row in rows
    ])

    agreement = np.mean(
        result["predictions"] == saved_predictions
    )

    max_difference = np.max(
        np.abs(
            result["probabilities"]
            - saved_probabilities
        )
    )

    probabilities_match = np.allclose(
        result["probabilities"],
        saved_probabilities,
        rtol=1e-5,
        atol=1e-5,
    )

    print(
        f"Prediction agreement: {agreement:.4%}"
    )

    print(
        f"Maximum probability difference: "
        f"{max_difference:.8f}"
    )

    print(
        f"Probabilities within tolerance: "
        f"{probabilities_match}"
    )

    return (
        agreement == 1.0
        and probabilities_match
    )


def main():
    """Verify inference against held-out ECG data."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=[*MODELS, "all"],
        default="all",
    )

    parser.add_argument(
        "--stage",
        choices=[*STAGE_ARRAYS, "all"],
        default="all",
    )

    parser.add_argument(
        "--protocol",
        choices=["benchmark", "patient"],
        default="benchmark",
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=512,
        help="Number of beats to verify. Use 0 for all.",
    )

    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit cannot be negative.")

    dataset_name = (
        "benchmark_ds2"
        if args.protocol == "benchmark"
        else "patient_test"
    )

    dataset_path = (
        Path("data/processed/research")
        / f"{dataset_name}.npz"
    )

    families = (
        MODELS
        if args.model == "all"
        else [args.model]
    )

    stages = (
        list(STAGE_ARRAYS)
        if args.stage == "all"
        else [args.stage]
    )

    results = []

    with np.load(
        dataset_path,
        allow_pickle=False,
    ) as data:

        selection = slice(
            None,
            args.limit or None,
        )

        waveforms = data["waveforms"][selection]
        labels = data["labels"][selection]
        beat_uids = data["beat_uids"][selection]

        print(
            f"Verification heartbeats: "
            f"{len(labels):,}"
        )

        for family in families:

            for stage in stages:

                print("\n" + "=" * 60)

                print(f"Model: {family}")
                print(f"Stage: {stage}")

                auxiliary_key = STAGE_ARRAYS[stage]

                auxiliary_features = (
                    None
                    if auxiliary_key is None
                    else data[auxiliary_key][selection]
                )

                engine = CardioNexusInference(
                    family=family,
                    stage=stage,
                    protocol=args.protocol,
                    device=args.device,
                )

                result = engine.predict(
                    waveforms,
                    auxiliary_features,
                )

                verified = verify_saved_predictions(
                    family,
                    stage,
                    args.protocol,
                    result,
                    beat_uids,
                    labels,
                )

                results.append(verified)

                print(
                    "Verification:",
                    "PASSED" if verified else "FAILED",
                )

    print("\n" + "=" * 60)

    print(
        f"Verified configurations: "
        f"{sum(results)}/{len(results)}"
    )

    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()