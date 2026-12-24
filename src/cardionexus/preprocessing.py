"""ECG signal preprocessing utilities."""

import numpy as np
from scipy.signal import butter, sosfiltfilt


def bandpass_filter(
    signal: np.ndarray,
    fs: float = 360,
    low_cut: float = 0.5,
    high_cut: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    """Apply zero-phase Butterworth band-pass filtering."""

    if signal.ndim != 1:
        raise ValueError("ECG signal must be one-dimensional.")

    if not np.isfinite(signal).all():
        raise ValueError("ECG signal contains invalid values.")

    if not 0 < low_cut < high_cut < fs / 2:
        raise ValueError("Invalid filter cutoff frequencies.")

    sos = butter(
        order,
        [low_cut, high_cut],
        btype="bandpass",
        fs=fs,
        output="sos",
    )

    return sosfiltfilt(sos, signal)

def select_preferred_channel(
    channel_names: list[str],
) -> tuple[int, str]:
    """Select the preferred ECG recording channel."""

    if not channel_names:
        raise ValueError("No ECG channels available.")

    for preferred in ("MLII", "II"):
        if preferred in channel_names:
            return (
                channel_names.index(preferred),
                preferred,
            )

    return 0, channel_names[0]


SAMPLES_BEFORE_R = 128
SAMPLES_AFTER_R = 126
HEARTBEAT_LENGTH = 255


def normalize_beat(beat: np.ndarray) -> np.ndarray:
    """Apply heartbeat-level z-score normalization."""

    mean = np.mean(beat)
    std = np.std(beat)

    if std < 1e-8:
        return beat - mean

    return (beat - mean) / std


def extract_heartbeat_window(
    signal: np.ndarray,
    sample: int,
) -> np.ndarray | None:
    """Extract and normalize a 255-sample heartbeat."""

    start = int(sample) - SAMPLES_BEFORE_R
    end = int(sample) + SAMPLES_AFTER_R + 1

    if start < 0 or end > len(signal):
        return None

    beat = signal[start:end]

    if len(beat) != HEARTBEAT_LENGTH:
        return None

    beat = normalize_beat(beat)

    return beat.astype(np.float32)