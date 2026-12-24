from types import SimpleNamespace

import numpy as np
import pytest

from cardionexus.dataset import ALL_RECORDS
from cardionexus.validation import (
    validate_dataset,
    validate_record,
)


@pytest.fixture
def mock_ecg(monkeypatch):
    record = SimpleNamespace(
        metadata=SimpleNamespace(fs=360),
        signals=SimpleNamespace(
            values=np.zeros((1000, 2))
        ),
    )

    annotations = SimpleNamespace(
        sample_indices=np.array([100, 300, 500])
    )

    monkeypatch.setattr(
        "cardionexus.validation.wfdb.read_record",
        lambda *args, **kwargs: record,
    )

    monkeypatch.setattr(
        "cardionexus.validation.wfdb.read_annotations",
        lambda *args, **kwargs: annotations,
    )

    return record, annotations


def test_valid_record(mock_ecg, tmp_path):
    result = validate_record("101", tmp_path)

    assert result["validation_status"] == "passed"
    assert result["sampling_frequency"] == 360
    assert result["number_of_samples"] == 1000
    assert result["number_of_channels"] == 2


def test_invalid_sampling_frequency(mock_ecg, tmp_path):
    record, _ = mock_ecg
    record.metadata.fs = 250

    with pytest.raises(ValueError, match="sampling frequency"):
        validate_record("101", tmp_path)


def test_nan_signal(mock_ecg, tmp_path):
    record, _ = mock_ecg
    record.signals.values[0, 0] = np.nan

    with pytest.raises(ValueError, match="missing"):
        validate_record("101", tmp_path)


def test_invalid_annotation(mock_ecg, tmp_path):
    _, annotations = mock_ecg
    annotations.sample_indices = np.array([1500])

    with pytest.raises(ValueError, match="boundaries"):
        validate_record("101", tmp_path)


def test_validate_dataset(monkeypatch, tmp_path):
    def mock_validate(record_id, data_dir):
        return {
            "record_id": record_id,
            "validation_status": "passed",
        }

    monkeypatch.setattr(
        "cardionexus.validation.validate_record",
        mock_validate,
    )

    results = validate_dataset(tmp_path)

    assert len(results) == 44
    assert [r["record_id"] for r in results] == list(ALL_RECORDS)
    assert all(
        r["validation_status"] == "passed" for r in results
    )


def test_dataset_validation_failure(monkeypatch, tmp_path):
    def mock_validate(record_id, data_dir):
        raise ValueError("Invalid ECG signal.")

    monkeypatch.setattr(
        "cardionexus.validation.validate_record",
        mock_validate,
    )

    with pytest.raises(
        ValueError,
        match=f"Record {ALL_RECORDS[0]} failed validation",
    ):
        validate_dataset(tmp_path)

@pytest.mark.parametrize(
    "shape",
    [
        (1000,),
        (0, 2),
        (1000, 0),
    ],
)
def test_invalid_ecg_dimensions(mock_ecg, tmp_path, shape):
    record, _ = mock_ecg
    record.signals.values = np.zeros(shape)

    with pytest.raises(ValueError, match="signal dimensions"):
        validate_record("101", tmp_path)


def test_empty_annotations(mock_ecg, tmp_path):
    _, annotations = mock_ecg
    annotations.sample_indices = np.array([], dtype=int)

    with pytest.raises(ValueError, match="No ECG annotations"):
        validate_record("101", tmp_path)


def test_main(monkeypatch, capsys):
    from cardionexus.validation import main

    results = [
        {
            "record_id": "101",
            "validation_status": "passed",
            "number_of_samples": 1000,
        },
        {
            "record_id": "102",
            "validation_status": "passed",
            "number_of_samples": 1500,
        },
    ]

    monkeypatch.setattr(
        "cardionexus.validation.validate_dataset",
        lambda data_dir: results,
    )

    main()

    output = capsys.readouterr().out

    assert "Record 101: PASSED" in output
    assert "Record 102: PASSED" in output
    assert "Validated 2 recordings." in output
    assert "Total samples per channel: 2,500" in output
