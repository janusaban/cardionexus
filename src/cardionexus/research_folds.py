"""Fixed research cross-validation fold assignments."""

import numpy as np

from cardionexus.annotations import CLASS_NAMES
from cardionexus.dataset import (
    DS1_RECORDS,
    PATIENT_DS1_RECORDS,
)

BENCHMARK_FOLD_RECORDS = (
    ("114", "115", "119", "124", "203"),
    ("101", "109", "118", "201", "207"),
    ("106", "215", "223", "230"),
    ("108", "205", "209", "220"),
    ("112", "116", "122", "208"),
)


def get_research_folds(
    record_ids: np.ndarray,
    labels: np.ndarray,
    protocol: str = "benchmark",
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return fixed record-grouped cross-validation folds."""

    record_ids = np.asarray(record_ids)
    labels = np.asarray(labels)

    if record_ids.ndim != 1 or record_ids.shape != labels.shape:
        raise ValueError("Invalid record or label dimensions.")

    if protocol == "benchmark":
        expected_records = set(DS1_RECORDS)

    elif protocol == "patient":
        expected_records = set(PATIENT_DS1_RECORDS)

    else:
        raise ValueError("Unknown evaluation protocol.")

    if set(record_ids) != expected_records:
        raise ValueError("Unexpected training records.")

    folds = []

    for fold_records in BENCHMARK_FOLD_RECORDS:

        validation_records = (
            set(fold_records) & expected_records
        )

        validation_mask = np.isin(
            record_ids,
            list(validation_records),
        )

        train_indices = np.flatnonzero(
            ~validation_mask
        )

        validation_indices = np.flatnonzero(
            validation_mask
        )

        if set(labels[train_indices]) != set(CLASS_NAMES):
            raise ValueError("Missing training class.")

        if set(labels[validation_indices]) != set(CLASS_NAMES):
            raise ValueError("Missing validation class.")

        folds.append((
            train_indices,
            validation_indices,
        ))

    return folds