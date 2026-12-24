"""Tree-based machine learning models for ECG classification."""

from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from cardionexus.baseline import (
    N_SPLITS,
    RANDOM_STATE,
    evaluate_model,
)


class BalancedXGBClassifier(ClassifierMixin, BaseEstimator):
    """XGBoost classifier supporting string labels and class weights."""

    def __init__(self, random_state=RANDOM_STATE):
        self.random_state = random_state

    def fit(self, features, labels):
        self.encoder_ = LabelEncoder()

        encoded_labels = self.encoder_.fit_transform(labels)
        self.classes_ = self.encoder_.classes_

        sample_weights = compute_sample_weight(
            class_weight="balanced",
            y=encoded_labels,
        )

        self.model_ = XGBClassifier(
            objective="multi:softprob",
            num_class=len(self.classes_),
            n_estimators=150,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            tree_method="hist",
            eval_metric="mlogloss",
            random_state=self.random_state,
            n_jobs=4,
        )

        self.model_.fit(
            features,
            encoded_labels,
            sample_weight=sample_weights,
        )

        return self

    def predict(self, features):
        predictions = self.model_.predict(features)

        return self.encoder_.inverse_transform(
            predictions.astype(int)
        )


def make_random_forest():
    """Create a class-balanced Random Forest model."""

    return RandomForestClassifier(
        n_estimators=120,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=4,
    )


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

    models = [
        (
            "Random Forest - RR",
            make_random_forest(),
            rr_features,
        ),
        (
            "Random Forest - waveform + RR",
            make_random_forest(),
            combined_features,
        ),
        (
            "XGBoost - RR",
            BalancedXGBClassifier(),
            rr_features,
        ),
        (
            "XGBoost - waveform + RR",
            BalancedXGBClassifier(),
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