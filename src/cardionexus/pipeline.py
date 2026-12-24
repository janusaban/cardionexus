"""End-to-end ECG record preprocessing pipeline."""

from dataclasses import dataclass

import numpy as np

from cardionexus.annotations import AAMI_MAP, RR_BEAT_SYMBOLS
from cardionexus.features import (
    compute_morphology_context,
    compute_rr_context,
    compute_rr_intervals,
    extract_morphology8_features,
)
from cardionexus.preprocessing import (
    HEARTBEAT_LENGTH,
    bandpass_filter,
    extract_heartbeat_window,
    select_preferred_channel,
)


@dataclass
class ProcessedRecord:
    """Container for processed ECG heartbeats."""

    record_id: str
    channel_name: str
    waveforms: np.ndarray
    rr_features: np.ndarray
    labels: np.ndarray
    sample_indices: np.ndarray


def process_record(
    record_id: str,
    signal: np.ndarray,
    channel_names: list[str],
    sample_indices: np.ndarray,
    symbols: list[str],
    fs: float = 360.0,
) -> ProcessedRecord:
    """Convert a continuous ECG record into labeled heartbeats."""

    if signal.ndim != 2 or signal.size == 0:
        raise ValueError("Invalid ECG signal dimensions.")

    if signal.shape[1] != len(channel_names):
        raise ValueError("Channel information mismatch.")

    if fs != 360:
        raise ValueError("Unexpected sampling frequency.")

    channel_index, channel_name = select_preferred_channel(
        channel_names
    )

    filtered_signal = bandpass_filter(
        signal[:, channel_index],
        fs=fs,
    )

    previous_rr, next_rr = compute_rr_intervals(
        sample_indices,
        symbols,
        fs=fs,
    )

    waveforms = []
    rr_features = []
    labels = []
    valid_samples = []

    for i, (sample, symbol) in enumerate(
        zip(sample_indices, symbols)
    ):
        label = AAMI_MAP.get(symbol)

        if label is None:
            continue

        if not np.isfinite(
            [previous_rr[i], next_rr[i]]
        ).all():
            continue

        beat = extract_heartbeat_window(
            filtered_signal,
            sample,
        )

        if beat is None:
            continue

        waveforms.append(beat)

        rr_features.append([
            previous_rr[i],
            next_rr[i],
        ])

        labels.append(label)
        valid_samples.append(sample)

    return ProcessedRecord(
        record_id=record_id,
        channel_name=channel_name,
        waveforms=np.asarray(
            waveforms, dtype=np.float32
        ).reshape(-1, HEARTBEAT_LENGTH),
        rr_features=np.asarray(
            rr_features, dtype=np.float32
        ).reshape(-1, 2),
        labels=np.asarray(labels, dtype=str),
        sample_indices=np.asarray(
            valid_samples, dtype=np.int64
        ),
    )


@dataclass
class ResearchProcessedRecord:
    """Research-compatible ECG record representation."""

    record_id: str
    channel_name: str

    waveforms: np.ndarray
    rr6: np.ndarray
    context13: np.ndarray
    morphology8: np.ndarray
    engineered21: np.ndarray

    labels: np.ndarray
    sample_indices: np.ndarray
    annotation_indices: np.ndarray
    rr_positions: np.ndarray
    annotation_symbols: np.ndarray
    beat_uids: np.ndarray


def process_research_record(
    record_id: str,
    signal: np.ndarray,
    channel_names: list[str],
    sample_indices: np.ndarray,
    symbols: list[str],
    fs: float = 360.0,
) -> ResearchProcessedRecord:
    """Process an ECG record using the original research features."""

    if signal.ndim != 2 or signal.size == 0:
        raise ValueError("Invalid ECG signal dimensions.")

    if signal.shape[1] != len(channel_names):
        raise ValueError("Channel information mismatch.")

    if fs != 360:
        raise ValueError("Unexpected sampling frequency.")

    samples = np.asarray(sample_indices, dtype=float)
    symbols = np.asarray(symbols)

    rr6_all, rhythm3_all = compute_rr_context(
        samples,
        symbols,
        fs=fs,
    )

    if (
        np.any(samples >= signal.shape[0])
        or np.any(samples != np.floor(samples))
    ):
        raise ValueError("Invalid heartbeat sample indices.")

    channel_index, channel_name = select_preferred_channel(
        channel_names
    )

    filtered_signal = bandpass_filter(
        signal[:, channel_index],
        fs=fs,
    )

    beat_annotation_indices = np.flatnonzero(
        np.isin(symbols, list(RR_BEAT_SYMBOLS))
    )

    beat_windows = [
        extract_heartbeat_window(
            filtered_signal,
            int(samples[index]),
        )
        for index in beat_annotation_indices
    ]

    morphology_context_all = compute_morphology_context(
        beat_windows
    )

    retained_positions = np.asarray([
        position
        for position, ann_index in enumerate(
            beat_annotation_indices
        )
        if (
            symbols[ann_index] in AAMI_MAP
            and beat_windows[position] is not None
        )
    ], dtype=np.int64)

    retained_annotations = beat_annotation_indices[
        retained_positions
    ]

    waveforms = np.asarray([
        beat_windows[position]
        for position in retained_positions
    ], dtype=np.float32).reshape(-1, HEARTBEAT_LENGTH)

    rr6 = rr6_all[
        retained_annotations
    ].astype(np.float32)

    rhythm3 = rhythm3_all[
        retained_annotations
    ].astype(np.float32)

    morphology_context4 = morphology_context_all[
        retained_positions
    ].astype(np.float32)

    context13 = np.column_stack([
        rr6,
        rhythm3,
        morphology_context4,
    ])

    morphology8 = extract_morphology8_features(
        waveforms
    )

    engineered21 = np.column_stack([
        context13,
        morphology8,
    ])

    labels = np.asarray([
        AAMI_MAP[symbols[index]]
        for index in retained_annotations
    ], dtype=str)

    valid_samples = samples[
        retained_annotations
    ].astype(np.int64)

    beat_uids = np.asarray([
        f"{record_id}:{index}:{sample}"
        for index, sample in zip(
            retained_annotations,
            valid_samples,
        )
    ], dtype=str)

    return ResearchProcessedRecord(
        record_id=record_id,
        channel_name=channel_name,
        waveforms=waveforms,
        rr6=rr6,
        context13=context13,
        morphology8=morphology8,
        engineered21=engineered21,
        labels=labels,
        sample_indices=valid_samples,
        annotation_indices=retained_annotations,
        rr_positions=retained_positions,
        annotation_symbols=symbols[retained_annotations],
        beat_uids=beat_uids,
    )