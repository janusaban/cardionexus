from pathlib import Path

import numpy as np
import pytest

from cardionexus.annotations import CLASS_NAMES
from cardionexus.dataset import (
    DS1_RECORDS,
    DS2_RECORDS,
    PATIENT_DS1_RECORDS,
    PATIENT_DS2_RECORDS,
)

PROCESSED_DIR = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
)

PARTITIONS = {
    "patient_train": PATIENT_DS1_RECORDS,
    "patient_test": PATIENT_DS2_RECORDS,
    "benchmark_ds1": DS1_RECORDS,
    "benchmark_ds2": DS2_RECORDS,
}

pytestmark = pytest.mark.skipif(
    not any(PROCESSED_DIR.glob("*.npz")),
    reason="Processed datasets have not been generated.",
)


@pytest.mark.parametrize(
    "name, expected_records",
    list(PARTITIONS.items()),
)
def test_processed_partition(name, expected_records):
    path = PROCESSED_DIR / f"{name}.npz"

    assert path.exists()

    with np.load(path, allow_pickle=False) as data:
        waveforms = data["waveforms"]
        rr_features = data["rr_features"]
        labels = data["labels"]
        record_ids = data["record_ids"]
        sample_indices = data["sample_indices"]
        channel_names = data["channel_names"]

        n = len(labels)

        assert n > 0
        assert waveforms.shape == (n, 255)
        assert rr_features.shape == (n, 2)
        assert labels.shape == (n,)
        assert record_ids.shape == (n,)
        assert sample_indices.shape == (n,)
        assert channel_names.shape == (n,)

        assert waveforms.dtype == np.float32
        assert rr_features.dtype == np.float32

        assert np.isfinite(waveforms).all()
        assert np.isfinite(rr_features).all()
        assert np.all(rr_features > 0)

        assert set(labels) == set(CLASS_NAMES)
        assert set(record_ids) == set(expected_records)
        assert set(channel_names) == {"MLII"}

        assert np.all(sample_indices >= 0)

        beat_keys = set(zip(record_ids, sample_indices))
        assert len(beat_keys) == n

        assert np.allclose(
            waveforms.mean(axis=1),
            0,
            atol=1e-5,
        )

        standard_deviations = waveforms.std(axis=1)

        assert np.all(
            np.isclose(standard_deviations, 1, atol=1e-4)
            | np.isclose(standard_deviations, 0, atol=1e-6)
        )


def load_beat_keys(name):
    path = PROCESSED_DIR / f"{name}.npz"

    with np.load(path, allow_pickle=False) as data:
        return set(zip(
            data["record_ids"],
            data["sample_indices"],
        ))


def test_partition_consistency():
    patient_train = load_beat_keys("patient_train")
    patient_test = load_beat_keys("patient_test")

    benchmark_ds1 = load_beat_keys("benchmark_ds1")
    benchmark_ds2 = load_beat_keys("benchmark_ds2")

    assert patient_train.isdisjoint(patient_test)
    assert benchmark_ds1.isdisjoint(benchmark_ds2)

    assert (
        patient_train | patient_test
        == benchmark_ds1 | benchmark_ds2
    )