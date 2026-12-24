"""Feature-fusion CNN for ECG heartbeat classification."""

import random

import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cardionexus.annotations import CLASS_NAMES

RANDOM_STATE = 42
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
NUM_EPOCHS = 20


STAGE_DIMENSIONS = {
    "S1": 0,
    "S2": 6,
    "S3": 13,
    "S4": 21,
}


CLASS_TO_INT = {
    label: index
    for index, label in enumerate(CLASS_NAMES)
}


def set_seed(seed: int) -> None:
    """Reset the random-number generators."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device() -> torch.device:
    """Select the available computing device."""

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


class ECGFeatureFusionCNN(nn.Module):
    """CNN combining waveform and engineered ECG features."""

    def __init__(
        self,
        num_aux_features: int,
        num_classes: int = 4,
    ):
        super().__init__()

        self.num_aux_features = num_aux_features

        self.conv1 = nn.Sequential(
            nn.Conv1d(
                in_channels=1,
                out_channels=32,
                kernel_size=7,
                padding=3,
            ),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )

        self.conv2 = nn.Sequential(
            nn.Conv1d(
                in_channels=32,
                out_channels=64,
                kernel_size=5,
                padding=2,
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )

        self.conv3 = nn.Sequential(
            nn.Conv1d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )

        self.global_pool = nn.AdaptiveAvgPool1d(1)

        if num_aux_features > 0:

            self.feature_branch = nn.Sequential(
                nn.Linear(num_aux_features, 64),
                nn.ReLU(),
                nn.Dropout(0.20),
                nn.Linear(64, 32),
                nn.ReLU(),
            )

            fusion_dim = 128 + 32 + num_aux_features

        else:

            self.feature_branch = None
            fusion_dim = 128

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(128, num_classes),
        )

    def forward(self, ecg, auxiliary_features):

        ecg_features = self.conv1(ecg)

        ecg_features = self.conv2(ecg_features)

        ecg_features = self.conv3(ecg_features)

        ecg_features = self.global_pool(ecg_features)

        ecg_features = ecg_features.squeeze(-1)

        if self.num_aux_features == 0:

            fused_features = ecg_features

        else:

            learned_features = self.feature_branch(
                auxiliary_features
            )

            fused_features = torch.cat(
                [
                    ecg_features,
                    learned_features,
                    auxiliary_features,
                ],
                dim=1,
            )

        return self.classifier(fused_features)


def fit_feature_preprocessor(training_features):
    """Fit auxiliary preprocessing on training rows only."""

    if training_features.shape[1] == 0:
        return None, None

    imputer = SimpleImputer(strategy="median")

    scaler = StandardScaler()

    training_imputed = imputer.fit_transform(
        training_features
    )

    scaler.fit(training_imputed)

    return imputer, scaler


def transform_features(features, imputer, scaler):
    """Apply previously fitted auxiliary preprocessing."""

    if features.shape[1] == 0:
        return features.astype(np.float32)

    features_imputed = imputer.transform(features)

    features_scaled = scaler.transform(
        features_imputed
    )

    return features_scaled.astype(np.float32)


def create_data_loader(
    ecg_beats,
    auxiliary_features,
    labels,
    shuffle=False,
):
    """Create a DataLoader for any feature stage."""

    dataset = TensorDataset(

        torch.tensor(
            ecg_beats[:, None, :],
            dtype=torch.float32,
        ),

        torch.tensor(
            auxiliary_features,
            dtype=torch.float32,
        ),

        torch.tensor(
            labels,
            dtype=torch.long,
        ),
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
    )


def calculate_class_weights(training_labels, device):
    """Calculate class weights from training labels only."""

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(CLASS_NAMES)),
        y=training_labels,
    )

    return torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device,
    )


def initialize_model(
    num_aux_features,
    class_weights,
    device,
):
    """Initialize the CNN, loss function, and optimizer."""

    model = ECGFeatureFusionCNN(
        num_aux_features=num_aux_features,
        num_classes=len(CLASS_NAMES),
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    return model, criterion, optimizer


def main():
    """Verify CNN architecture for all feature stages."""

    device = select_device()

    print(f"Using device: {device}")

    expected_parameters = {
        "S1": 52740,
        "S2": 60132,
        "S3": 61476,
        "S4": 63012,
    }

    for stage, num_aux_features in STAGE_DIMENSIONS.items():

        set_seed(RANDOM_STATE)

        model = ECGFeatureFusionCNN(
            num_aux_features=num_aux_features,
        ).to(device)

        model.eval()

        ecg = torch.zeros(
            (4, 1, 255),
            device=device,
        )

        auxiliary = torch.zeros(
            (4, num_aux_features),
            device=device,
        )

        with torch.no_grad():

            output = model(ecg, auxiliary)

        n_parameters = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )

        assert output.shape == (4, len(CLASS_NAMES))

        assert n_parameters == expected_parameters[stage], (
            f"{stage}: Unexpected parameter count. "
            f"Expected {expected_parameters[stage]}, "
            f"received {n_parameters}."
        )

        print(f"\nStage: {stage}")
        print(f"Auxiliary features: {num_aux_features}")
        print(f"Trainable parameters: {n_parameters:,}")
        print(f"Output shape: {tuple(output.shape)}")
        print("Architecture verification: PASSED")

    print("\nAll CNN architectures verified.")


if __name__ == "__main__":
    main()