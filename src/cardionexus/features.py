"""ECG heartbeat feature extraction."""

import numpy as np
from scipy.stats import kurtosis, skew

from cardionexus.annotations import RR_BEAT_SYMBOLS
from cardionexus.preprocessing import HEARTBEAT_LENGTH


def compute_rr_intervals(
    sample_indices: np.ndarray,
    symbols: list[str] | np.ndarray,
    fs: float = 360.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate previous and next RR intervals in seconds."""

    samples = np.asarray(sample_indices, dtype=float)
    symbols = np.asarray(symbols)

    if samples.ndim != 1 or samples.shape != symbols.shape:
        raise ValueError("Invalid annotation dimensions.")

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Invalid sampling frequency.")

    if not np.isfinite(samples).all() or np.any(samples < 0):
        raise ValueError("Invalid annotation samples.")

    previous_rr = np.full(len(samples), np.nan)
    next_rr = np.full(len(samples), np.nan)

    beat_indices = np.flatnonzero(
        np.isin(symbols, list(RR_BEAT_SYMBOLS))
    )

    beat_samples = samples[beat_indices]
    intervals = np.diff(beat_samples) / fs

    if np.any(intervals <= 0):
        raise ValueError("Beat samples must be strictly increasing.")

    previous_rr[beat_indices[1:]] = intervals
    next_rr[beat_indices[:-1]] = intervals

    return previous_rr, next_rr



RR_HISTORY = 10
MIN_RR_HISTORY = 3


RR_FEATURE_NAMES = (
    "rr_pre_sec",
    "rr_post_sec",
    "rr_local_median_sec",
    "rr_pre_norm",
    "rr_post_norm",
    "rr_pre_post_ratio",
)


RHYTHM_FEATURE_NAMES = (
    "rr_history_mean_sec",
    "rr_history_std_sec",
    "rr_history_cv",
)


def compute_rr_context(
    sample_indices: np.ndarray,
    symbols: list[str] | np.ndarray,
    fs: float = 360.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract six RR features and three rhythm-history features."""

    samples = np.asarray(sample_indices, dtype=float)
    symbols = np.asarray(symbols)

    previous_rr, next_rr = compute_rr_intervals(
        samples,
        symbols,
        fs,
    )

    rr_features = np.full(
        (len(samples), 6),
        np.nan,
        dtype=np.float64,
    )

    rhythm_features = np.full(
        (len(samples), 3),
        np.nan,
        dtype=np.float64,
    )

    rr_features[:, 0] = previous_rr
    rr_features[:, 1] = next_rr

    beat_indices = np.flatnonzero(
        np.isin(symbols, list(RR_BEAT_SYMBOLS))
    )

    beat_samples = samples[beat_indices]

    for position, ann_index in enumerate(beat_indices):
        pre_rr = previous_rr[ann_index]
        post_rr = next_rr[ann_index]

        if np.isfinite(pre_rr) and np.isfinite(post_rr):
            rr_features[ann_index, 5] = pre_rr / post_rr

        history_start = max(
            0,
            position - (RR_HISTORY + 1),
        )

        history_samples = beat_samples[
            history_start:position
        ]

        if len(history_samples) < MIN_RR_HISTORY + 1:
            continue

        history = np.diff(history_samples) / fs

        local_median = float(np.median(history))
        history_mean = float(np.mean(history))
        history_std = float(np.std(history))

        rr_features[ann_index, 2] = local_median

        if np.isfinite(pre_rr):
            rr_features[ann_index, 3] = (
                pre_rr / local_median
            )

        if np.isfinite(post_rr):
            rr_features[ann_index, 4] = (
                post_rr / local_median
            )

        rhythm_features[ann_index] = [
            history_mean,
            history_std,
            history_std / history_mean,
        ]

    return rr_features, rhythm_features


MORPH_HISTORY = 5
MIN_MORPH_HISTORY = 3


MORPH_CONTEXT_FEATURE_NAMES = (
    "morph_corr_prev",
    "morph_dist_prev",
    "morph_corr_template",
    "morph_dist_template",
)


CONTEXT_FEATURE_NAMES = (
    RR_FEATURE_NAMES
    + RHYTHM_FEATURE_NAMES
    + MORPH_CONTEXT_FEATURE_NAMES
)


def morphology_correlation(
    beat_a: np.ndarray | None,
    beat_b: np.ndarray | None,
) -> float:
    """Calculate Pearson correlation between two heartbeats."""

    if beat_a is None or beat_b is None:
        return np.nan

    if len(beat_a) != len(beat_b):
        return np.nan

    if np.std(beat_a) < 1e-8 or np.std(beat_b) < 1e-8:
        return np.nan

    return float(np.corrcoef(beat_a, beat_b)[0, 1])


def morphology_distance(
    beat_a: np.ndarray | None,
    beat_b: np.ndarray | None,
) -> float:
    """Calculate RMS distance between two heartbeats."""

    if beat_a is None or beat_b is None:
        return np.nan

    if len(beat_a) != len(beat_b):
        return np.nan

    difference = beat_a - beat_b

    return float(
        np.sqrt(np.mean(difference ** 2))
    )


def compute_morphology_context(
    beat_windows: list[np.ndarray | None],
) -> np.ndarray:
    """Calculate four contextual morphology features per beat."""

    features = np.full(
        (len(beat_windows), 4),
        np.nan,
        dtype=np.float64,
    )

    for position, beat in enumerate(beat_windows):

        if beat is None:
            continue

        previous_beat = (
            beat_windows[position - 1]
            if position > 0
            else None
        )

        features[position, 0] = morphology_correlation(
            beat,
            previous_beat,
        )

        features[position, 1] = morphology_distance(
            beat,
            previous_beat,
        )

        history_start = max(
            0,
            position - MORPH_HISTORY,
        )

        history = [
            previous
            for previous in beat_windows[
                history_start:position
            ]
            if previous is not None
        ]

        if len(history) >= MIN_MORPH_HISTORY:

            local_template = np.median(
                np.stack(history, axis=0),
                axis=0,
            ).astype(np.float32)

            features[position, 2] = morphology_correlation(
                beat,
                local_template,
            )

            features[position, 3] = morphology_distance(
                beat,
                local_template,
            )

    return features


MORPHOLOGY8_FEATURE_NAMES = (
    "minimum_amplitude",
    "maximum_amplitude",
    "peak_to_peak",
    "mean_absolute_amplitude",
    "skewness",
    "kurtosis",
    "mean_absolute_derivative",
    "maximum_absolute_derivative",
)


ENGINEERED21_FEATURE_NAMES = (
    CONTEXT_FEATURE_NAMES
    + MORPHOLOGY8_FEATURE_NAMES
)


def extract_morphology8_features(
    beats: np.ndarray,
) -> np.ndarray:
    """Extract eight explicit morphology descriptors."""

    beats = np.asarray(beats)

    if beats.ndim != 2 or beats.shape[1] != HEARTBEAT_LENGTH:
        raise ValueError("Invalid heartbeat dimensions.")

    if not np.isfinite(beats).all():
        raise ValueError("Heartbeat contains invalid values.")

    if len(beats) == 0:
        return np.empty((0, 8), dtype=np.float32)

    minimum_amplitude = np.min(beats, axis=1)
    maximum_amplitude = np.max(beats, axis=1)
    peak_to_peak = np.ptp(beats, axis=1)

    mean_absolute_amplitude = np.mean(
        np.abs(beats),
        axis=1,
    )

    skewness = np.full(len(beats), np.nan)
    excess_kurtosis = np.full(len(beats), np.nan)

    nonconstant = peak_to_peak > 0

    if np.any(nonconstant):
        skewness[nonconstant] = skew(
            beats[nonconstant],
            axis=1,
            bias=False,
        )

        excess_kurtosis[nonconstant] = kurtosis(
            beats[nonconstant],
            axis=1,
            fisher=True,
            bias=False,
        )

    first_difference = np.diff(beats, axis=1)

    mean_absolute_derivative = np.mean(
        np.abs(first_difference),
        axis=1,
    )

    maximum_absolute_derivative = np.max(
        np.abs(first_difference),
        axis=1,
    )

    return np.column_stack([
        minimum_amplitude,
        maximum_amplitude,
        peak_to_peak,
        mean_absolute_amplitude,
        skewness,
        excess_kurtosis,
        mean_absolute_derivative,
        maximum_absolute_derivative,
    ]).astype(np.float32)