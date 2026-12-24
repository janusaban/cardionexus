import numpy as np
import pytest

from cardionexus.preprocessing import (
    bandpass_filter,
    extract_heartbeat_window,
    normalize_beat,
    select_preferred_channel,
)


def test_filter_preserves_shape():
    t = np.arange(3600) / 360
    signal = np.sin(2 * np.pi * 10 * t)

    filtered = bandpass_filter(signal)

    assert filtered.shape == signal.shape


def test_filter_preserves_passband():
    fs = 360

    t = np.arange(fs * 60) / fs
    signal = np.sin(2 * np.pi * 10 * t)

    filtered = bandpass_filter(signal)

    margin = fs * 10

    np.testing.assert_allclose(
        filtered[margin:-margin],
        signal[margin:-margin],
        atol=0.01,
    )


def test_filter_attenuates_high_frequency():
    t = np.arange(3600) / 360
    signal = np.sin(2 * np.pi * 100 * t)

    filtered = bandpass_filter(signal)

    assert np.std(filtered[360:-360]) < 0.05


def test_invalid_signal_dimensions():
    signal = np.zeros((1000, 2))

    with pytest.raises(ValueError, match="one-dimensional"):
        bandpass_filter(signal)


def test_invalid_cutoff():
    signal = np.zeros(1000)

    with pytest.raises(ValueError, match="cutoff"):
        bandpass_filter(signal, high_cut=200)


@pytest.mark.parametrize(
    "channels, expected",
    [
        (["V1", "MLII"], (1, "MLII")),
        (["V1", "II"], (1, "II")),
        (["V1", "V5"], (0, "V1")),
    ],
)
def test_channel_selection(channels, expected):
    assert select_preferred_channel(channels) == expected


def test_empty_channels():
    with pytest.raises(ValueError, match="No ECG channels"):
        select_preferred_channel([])


def test_normalize_beat():
    beat = np.arange(255, dtype=float)
    normalized = normalize_beat(beat)

    assert np.isclose(normalized.mean(), 0)
    assert np.isclose(normalized.std(), 1)


def test_constant_beat():
    beat = np.ones(255)
    normalized = normalize_beat(beat)

    assert np.all(normalized == 0)


def test_heartbeat_window():
    signal = np.arange(1000, dtype=float)

    beat = extract_heartbeat_window(signal, 500)

    assert beat.shape == (255,)
    assert beat.dtype == np.float32
    assert np.isclose(beat.mean(), 0, atol=1e-6)


def test_incomplete_heartbeat_start():
    signal = np.arange(1000, dtype=float)

    assert extract_heartbeat_window(signal, 50) is None


def test_incomplete_heartbeat_end():
    signal = np.arange(1000, dtype=float)

    assert extract_heartbeat_window(signal, 950) is None

@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_filter_invalid_values(invalid_value):
    signal = np.zeros(1000)
    signal[100] = invalid_value

    with pytest.raises(ValueError, match="invalid values"):
        bandpass_filter(signal)
