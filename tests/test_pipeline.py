import numpy as np
import pytest

from cardionexus.pipeline import process_record


@pytest.fixture
def synthetic_ecg():
    fs = 360
    t = np.arange(2000) / fs

    signal = np.column_stack([
        np.sin(2 * np.pi * 5 * t),
        np.sin(2 * np.pi * 10 * t),
    ])

    return signal


def test_process_record(synthetic_ecg):
    samples = np.array([300, 600, 900, 1200, 1500])
    symbols = ["N", "N", "V", "F", "N"]

    result = process_record(
        record_id="101",
        signal=synthetic_ecg,
        channel_names=["V1", "MLII"],
        sample_indices=samples,
        symbols=symbols,
    )

    assert result.record_id == "101"
    assert result.channel_name == "MLII"
    assert result.waveforms.shape == (3, 255)
    assert result.rr_features.shape == (3, 2)
    assert result.labels.tolist() == ["N", "V", "F"]
    assert result.sample_indices.tolist() == [600, 900, 1200]

    assert np.isfinite(result.waveforms).all()
    assert np.isfinite(result.rr_features).all()

    np.testing.assert_allclose(
        result.rr_features,
        300 / 360,
        rtol=1e-6,
    )


def test_excluded_annotations(synthetic_ecg):
    samples = np.array([300, 600, 900, 1200])
    symbols = ["N", "Q", "V", "N"]

    result = process_record(
        record_id="101",
        signal=synthetic_ecg,
        channel_names=["MLII", "V1"],
        sample_indices=samples,
        symbols=symbols,
    )

    assert result.labels.tolist() == ["V"]
    assert result.waveforms.shape == (1, 255)


def test_empty_processed_record(synthetic_ecg):
    result = process_record(
        record_id="101",
        signal=synthetic_ecg,
        channel_names=["MLII", "V1"],
        sample_indices=np.array([300]),
        symbols=["N"],
    )

    assert result.waveforms.shape == (0, 255)
    assert result.rr_features.shape == (0, 2)
    assert len(result.labels) == 0


@pytest.mark.parametrize(
    "shape",
    [
        (1000,),
        (0, 2),
        (1000, 0),
    ],
)
def test_invalid_ecg_dimensions(shape):
    with pytest.raises(ValueError, match="signal dimensions"):
        process_record(
            record_id="101",
            signal=np.zeros(shape),
            channel_names=["MLII", "V1"],
            sample_indices=np.array([300]),
            symbols=["N"],
        )


def test_channel_information_mismatch(synthetic_ecg):
    with pytest.raises(ValueError, match="Channel information"):
        process_record(
            record_id="101",
            signal=synthetic_ecg,
            channel_names=["MLII"],
            sample_indices=np.array([300]),
            symbols=["N"],
        )


def test_invalid_sampling_frequency(synthetic_ecg):
    with pytest.raises(ValueError, match="sampling frequency"):
        process_record(
            record_id="101",
            signal=synthetic_ecg,
            channel_names=["MLII", "V1"],
            sample_indices=np.array([300]),
            symbols=["N"],
            fs=250,
        )


def test_incomplete_heartbeat_windows(synthetic_ecg):
    samples = np.array([50, 100, 500, 1700, 1900, 1950])
    symbols = ["N"] * len(samples)

    result = process_record(
        record_id="101",
        signal=synthetic_ecg,
        channel_names=["MLII", "V1"],
        sample_indices=samples,
        symbols=symbols,
    )

    assert result.sample_indices.tolist() == [500, 1700]
    assert result.waveforms.shape == (2, 255)
    assert result.rr_features.shape == (2, 2)


def test_research_record_retention(synthetic_ecg):
    from cardionexus.pipeline import process_research_record

    samples = np.array([
        100, 300, 600, 750, 900, 1200, 1500,
    ])

    symbols = ["+", "N", "N", "+", "Q", "V", "N"]

    result = process_research_record(
        record_id="101",
        signal=synthetic_ecg,
        channel_names=["MLII", "V1"],
        sample_indices=samples,
        symbols=symbols,
    )

    assert result.waveforms.shape == (4, 255)
    assert result.rr6.shape == (4, 6)
    assert result.context13.shape == (4, 13)
    assert result.morphology8.shape == (4, 8)
    assert result.engineered21.shape == (4, 21)

    assert result.labels.tolist() == [
        "N", "N", "V", "N"
    ]

    assert result.annotation_indices.tolist() == [
        1, 2, 5, 6
    ]

    assert result.rr_positions.tolist() == [
        0, 1, 3, 4
    ]

    assert np.isnan(result.rr6[0, 0])
    assert np.isnan(result.rr6[-1, 1])

    assert result.rr6[2, 0] == pytest.approx(
        300 / 360
    )

    assert np.isfinite(
        result.context13[2, 11:13]
    ).all()

    assert result.beat_uids.tolist() == [
        "101:1:300",
        "101:2:600",
        "101:5:1200",
        "101:6:1500",
    ]


def test_research_incomplete_windows(synthetic_ecg):
    from cardionexus.pipeline import process_research_record

    samples = np.array([
        50, 100, 500, 1700, 1900, 1950
    ])

    result = process_research_record(
        record_id="101",
        signal=synthetic_ecg,
        channel_names=["MLII", "V1"],
        sample_indices=samples,
        symbols=["N"] * len(samples),
    )

    assert result.sample_indices.tolist() == [
        500, 1700
    ]

    assert result.engineered21.shape == (2, 21)


def test_research_single_heartbeat(synthetic_ecg):
    from cardionexus.pipeline import process_research_record

    result = process_research_record(
        record_id="101",
        signal=synthetic_ecg,
        channel_names=["MLII", "V1"],
        sample_indices=np.array([500]),
        symbols=["N"],
    )

    assert result.waveforms.shape == (1, 255)
    assert result.engineered21.shape == (1, 21)
    assert np.isnan(result.rr6).all()

    assert result.labels.tolist() == ["N"]


def test_research_empty_record(synthetic_ecg):
    from cardionexus.pipeline import process_research_record

    result = process_research_record(
        record_id="101",
        signal=synthetic_ecg,
        channel_names=["MLII", "V1"],
        sample_indices=np.array([500]),
        symbols=["Q"],
    )

    assert result.waveforms.shape == (0, 255)
    assert result.rr6.shape == (0, 6)
    assert result.context13.shape == (0, 13)
    assert result.morphology8.shape == (0, 8)
    assert result.engineered21.shape == (0, 21)