from pathlib import Path

import numpy as np
import pytest

from cardionexus.annotations import AAMI_MAP, CLASS_NAMES
from cardionexus.research_folds import get_research_folds

DATA_DIR = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
    / "research"
)

pytestmark = pytest.mark.skipif(
    not any(DATA_DIR.glob("*.npz")),
    reason="Research datasets have not been generated.",
)


@pytest.mark.parametrize(
    "name, expected_count",
    [
        ("benchmark_ds1", 50992),
        ("benchmark_ds2", 49686),
        ("patient_train", 49029),
        ("patient_test", 51649),
    ],
)
def test_research_dataset_alignment(
    name,
    expected_count,
):
    path = DATA_DIR / f"{name}.npz"

    with np.load(path, allow_pickle=False) as data:

        waveforms = data["waveforms"]
        rr6 = data["rr6"]
        context13 = data["context13"]
        morphology8 = data["morphology8"]
        engineered21 = data["engineered21"]
        labels = data["labels"]
        beat_uids = data["beat_uids"]

        n = len(labels)

        assert n == expected_count

        assert waveforms.shape == (n, 255)
        assert rr6.shape == (n, 6)
        assert context13.shape == (n, 13)
        assert morphology8.shape == (n, 8)
        assert engineered21.shape == (n, 21)

        assert len(beat_uids) == n
        assert len(np.unique(beat_uids)) == n

        assert np.isfinite(waveforms).all()

        assert not np.isinf(engineered21).any()
        assert set(labels) == set(CLASS_NAMES)

        np.testing.assert_allclose(
            context13[:, :6],
            rr6,
            equal_nan=True,
        )

        np.testing.assert_allclose(
            engineered21[:, :13],
            context13,
            equal_nan=True,
        )

        np.testing.assert_allclose(
            engineered21[:, 13:],
            morphology8,
            equal_nan=True,
        )

        expected_labels = np.asarray([
            AAMI_MAP[symbol]
            for symbol in data["annotation_symbols"]
        ])

        np.testing.assert_array_equal(
            labels,
            expected_labels,
        )

        expected_uids = np.asarray([
            f"{record_id}:{index}:{sample}"
            for record_id, index, sample in zip(
                data["record_ids"],
                data["annotation_indices"],
                data["sample_indices"],
            )
        ])

        np.testing.assert_array_equal(
            beat_uids,
            expected_uids,
        )


def load_beat_uids(name):
    with np.load(
        DATA_DIR / f"{name}.npz",
        allow_pickle=False,
    ) as data:

        return set(data["beat_uids"])


def test_research_partition_consistency():
    ds1 = load_beat_uids("benchmark_ds1")
    ds2 = load_beat_uids("benchmark_ds2")

    train = load_beat_uids("patient_train")
    test = load_beat_uids("patient_test")

    assert ds1.isdisjoint(ds2)
    assert train.isdisjoint(test)

    assert ds1 | ds2 == train | test


@pytest.mark.parametrize(
    "name, protocol, expected_sizes",
    [
        (
            "benchmark_ds1",
            "benchmark",
            [10411, 10491, 10248, 9469, 10373],
        ),
        (
            "patient_train",
            "patient",
            [10411, 8528, 10248, 9469, 10373],
        ),
    ],
)
def test_fixed_research_folds(
    name,
    protocol,
    expected_sizes,
):
    with np.load(
        DATA_DIR / f"{name}.npz",
        allow_pickle=False,
    ) as data:

        record_ids = data["record_ids"]
        labels = data["labels"]

    folds = get_research_folds(
        record_ids,
        labels,
        protocol,
    )

    assert len(folds) == 5

    assert [
        len(validation_indices)
        for _, validation_indices in folds
    ] == expected_sizes

    all_validation_indices = []

    for train_indices, validation_indices in folds:

        assert set(
            record_ids[train_indices]
        ).isdisjoint(
            record_ids[validation_indices]
        )

        assert set(
            labels[validation_indices]
        ) == set(CLASS_NAMES)

        all_validation_indices.extend(
            validation_indices
        )

    assert sorted(all_validation_indices) == list(
        range(len(labels))
    )