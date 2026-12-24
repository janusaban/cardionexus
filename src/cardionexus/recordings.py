"""Continuous ECG recording access for CardioNexus."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import wfdb
from fastapi import APIRouter, HTTPException, Query

from cardionexus.annotations import AAMI_MAP
from cardionexus.dataset import DS2_RECORDS
from cardionexus.preprocessing import (
    bandpass_filter,
    select_preferred_channel,
)

RAW_DATA_DIR = Path("data/raw")

DATASET_PATH = Path(
    "data/processed/research/benchmark_ds2.npz"
)

SignalKind = Literal["raw", "filtered"]


router = APIRouter(
    prefix="/api/records",
    tags=["Continuous ECG"],
)


@lru_cache(maxsize=1)
def load_heartbeat_metadata():
    """Load processed heartbeat identifiers and positions."""

    if not DATASET_PATH.is_file():

        raise HTTPException(
            status_code=503,
            detail="Processed dataset unavailable.",
        )

    with np.load(
        DATASET_PATH,
        allow_pickle=False,
    ) as data:

        return {
            key: data[key]
            for key in (
                "record_ids",
                "sample_indices",
                "annotation_indices",
                "annotation_symbols",
                "beat_uids",
                "labels",
                "channel_names",
            )
        }


@lru_cache(maxsize=4)
def load_recording(record_id: str):
    """Load the preferred ECG channel and filter the full recording."""

    if record_id not in DS2_RECORDS:

        raise HTTPException(
            status_code=404,
            detail="Benchmark ECG recording not found.",
        )

    record_path = RAW_DATA_DIR / record_id

    try:

        record = wfdb.read_record(
            str(record_path),
            layout="uniform",
            kind="physical",
        )

        annotations = wfdb.read_annotations(
            str(record_path) + ".atr"
        )

    except OSError as exc:

        raise HTTPException(
            status_code=503,
            detail="Raw ECG recording unavailable.",
        ) from exc

    signal = np.asarray(
        record.signals.values
    )

    fs = float(record.metadata.fs)

    channel_names = [
        channel.name
        for channel in record.metadata.signals
    ]

    if signal.ndim != 2 or signal.size == 0:

        raise ValueError(
            "Invalid ECG signal dimensions."
        )

    if signal.shape[1] != len(channel_names):

        raise ValueError(
            "Channel information mismatch."
        )

    if fs != 360:

        raise ValueError(
            "Unexpected sampling frequency."
        )

    channel_index, channel_name = (
        select_preferred_channel(
            channel_names
        )
    )

    raw_signal = signal[:, channel_index]

    filtered_signal = bandpass_filter(
        raw_signal,
        fs=fs,
    )

    return {
        "record_id": record_id,
        "channel_name": channel_name,
        "sampling_frequency": fs,
        "number_of_samples": len(raw_signal),
        "duration_seconds": len(raw_signal) / fs,
        "raw": raw_signal,
        "filtered": filtered_signal,
        "annotation_samples": np.asarray(
            annotations.sample_indices
        ),
        "annotation_symbols": np.asarray(
            annotations.symbols
        ),
    }


@lru_cache(maxsize=22)
def load_record_markers(record_id: str):
    """Align processed heartbeats with original WFDB annotations."""

    recording = load_recording(
        record_id
    )

    metadata = load_heartbeat_metadata()

    indices = np.flatnonzero(
        metadata["record_ids"] == record_id
    )

    sample_indices = metadata["sample_indices"][
        indices
    ].astype(int)

    annotation_indices = metadata[
        "annotation_indices"
    ][indices].astype(int)

    original_samples = recording[
        "annotation_samples"
    ]

    original_symbols = recording[
        "annotation_symbols"
    ]

    if (
        np.any(annotation_indices < 0)
        or np.any(
            annotation_indices >= len(original_samples)
        )
    ):

        raise ValueError(
            "Invalid annotation index."
        )

    if not np.array_equal(
        sample_indices,
        original_samples[annotation_indices],
    ):

        raise ValueError(
            "Heartbeat sample alignment mismatch."
        )

    if not np.array_equal(
        metadata["annotation_symbols"][indices],
        original_symbols[annotation_indices],
    ):

        raise ValueError(
            "Heartbeat annotation symbol mismatch."
        )

    if not np.all(
        metadata["channel_names"][indices]
        == recording["channel_name"]
    ):

        raise ValueError(
            "Processed ECG channel mismatch."
        )

    fs = recording["sampling_frequency"]

    markers = []

    for row_index, sample, annotation_index in zip(
        indices,
        sample_indices,
        annotation_indices,
    ):

        symbol = str(
            original_symbols[annotation_index]
        )

        label = str(
            metadata["labels"][row_index]
        )

        if AAMI_MAP.get(symbol) != label:

            raise ValueError(
                "Heartbeat class mapping mismatch."
            )

        markers.append({
            "row_index": int(row_index),
            "record_id": record_id,
            "beat_uid": str(
                metadata["beat_uids"][row_index]
            ),
            "sample_index": int(sample),
            "annotation_index": int(
                annotation_index
            ),
            "time_seconds": float(sample / fs),
            "original_symbol": symbol,
            "reference_label": label,
        })

    return markers


def recording_information(recording):
    """Return metadata without returning full signal arrays."""

    return {
        "record_id": recording["record_id"],
        "channel_name": recording["channel_name"],
        "sampling_frequency": recording[
            "sampling_frequency"
        ],
        "number_of_samples": recording[
            "number_of_samples"
        ],
        "duration_seconds": recording[
            "duration_seconds"
        ],
    }


@router.get("/{record_id}/metadata")
def get_recording_metadata(record_id: str):
    """Return continuous ECG recording information."""

    recording = load_recording(
        record_id
    )

    markers = load_record_markers(
        record_id
    )

    return {
        **recording_information(recording),
        "classified_heartbeats": len(markers),
    }


@router.get("/{record_id}/annotations")
def get_recording_annotations(
    record_id: str,
    start: float = Query(default=0, ge=0),
    end: float | None = Query(default=None, gt=0),
):
    """Return retained heartbeat annotations within a time interval."""

    recording = load_recording(
        record_id
    )

    markers = load_record_markers(
        record_id
    )

    duration = recording[
        "duration_seconds"
    ]

    if end is None:
        end = duration

    end = min(end, duration)

    if start >= end:

        raise HTTPException(
            status_code=422,
            detail="Invalid recording interval.",
        )

    selected = [
        marker
        for marker in markers
        if start <= marker["time_seconds"] < end
    ]

    return {
        "record_id": record_id,
        "start_seconds": start,
        "end_seconds": end,
        "total": len(selected),
        "annotations": selected,
    }


@router.get("/{record_id}/signal")
def get_recording_signal(
    record_id: str,
    start: float = Query(default=0, ge=0),
    duration: float = Query(
        default=10,
        gt=0,
        le=60,
    ),
    kind: SignalKind = "filtered",
):
    """Return a full-resolution continuous ECG segment."""

    recording = load_recording(
        record_id
    )

    markers = load_record_markers(
        record_id
    )

    fs = recording[
        "sampling_frequency"
    ]

    number_of_samples = recording[
        "number_of_samples"
    ]

    start_sample = int(round(start * fs))  # noqa: RUF046

    if start_sample >= number_of_samples:

        raise HTTPException(
            status_code=422,
            detail="Start time exceeds recording duration.",
        )

    window_samples = max(
    1,
    int(round(duration * fs)),  # noqa: RUF046
)

    end_sample = min(
        start_sample + window_samples,
        number_of_samples,
    )

    signal = recording[kind][
        start_sample:end_sample
    ]

    time_axis = np.arange(
        start_sample,
        end_sample,
    ) / fs

    selected_markers = []

    for marker in markers:

        sample = marker["sample_index"]

        if start_sample <= sample < end_sample:

            selected_markers.append({
                **marker,
                "amplitude": float(
                    recording[kind][sample]
                ),
            })

    return {
        **recording_information(recording),
        "signal_kind": kind,
        "start_sample": start_sample,
        "end_sample_exclusive": end_sample,
        "start_seconds": start_sample / fs,
        "end_seconds": end_sample / fs,
        "number_of_returned_samples": len(signal),
        "time_seconds": time_axis.tolist(),
        "signal": signal.tolist(),
        "annotations": selected_markers,
    }


@router.get("/{record_id}/overview")
def get_recording_overview(
    record_id: str,
    bins: int = Query(
        default=1200,
        ge=100,
        le=2000,
    ),
    kind: SignalKind = "filtered",
):
    """Return a compressed full-recording envelope for navigation."""

    recording = load_recording(
        record_id
    )

    signal = recording[kind]

    fs = recording[
        "sampling_frequency"
    ]

    bins = min(
        bins,
        len(signal),
    )

    edges = np.linspace(
        0,
        len(signal),
        bins + 1,
        dtype=int,
    )

    minimum_values = np.minimum.reduceat(
        signal,
        edges[:-1],
    )

    maximum_values = np.maximum.reduceat(
        signal,
        edges[:-1],
    )

    time_seconds = (
        edges[:-1] + edges[1:]
    ) / (2 * fs)

    return {
        **recording_information(recording),
        "signal_kind": kind,
        "bins": bins,
        "time_seconds": time_seconds.tolist(),
        "minimum_values": minimum_values.tolist(),
        "maximum_values": maximum_values.tolist(),
    }