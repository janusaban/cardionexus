"""Generate machine learning datasets from MIT-BIH records."""

from pathlib import Path

import numpy as np
import wfdb

from cardionexus.annotations import AAMI_MAP, CLASS_NAMES
from cardionexus.dataset import (
    ALL_RECORDS,
    DS1_RECORDS,
    DS2_RECORDS,
    PATIENT_DS1_RECORDS,
    PATIENT_DS2_RECORDS,
)
from cardionexus.pipeline import ProcessedRecord, process_record


def load_and_process_record(
    record_id: str,
    data_dir: Path,
) -> tuple[ProcessedRecord, int]:
    """Load and preprocess one MIT-BIH recording."""

    record_path = data_dir / record_id

    record = wfdb.read_record(
        str(record_path),
        layout="uniform",
        kind="physical",
    )

    annotations = wfdb.read_annotations(
        str(record_path) + ".atr"
    )

    channel_names = [
        channel.name
        for channel in record.metadata.signals
    ]

    symbols = list(annotations.symbols)

    target_count = sum(
        symbol in AAMI_MAP for symbol in symbols
    )

    result = process_record(
        record_id=record_id,
        signal=record.signals.values,
        channel_names=channel_names,
        sample_indices=annotations.sample_indices,
        symbols=symbols,
        fs=record.metadata.fs,
    )

    return result, target_count


def save_partition(
    records: list[ProcessedRecord],
    output_path: Path,
) -> None:
    """Combine processed records and save a dataset partition."""

    waveforms = np.concatenate([
        record.waveforms for record in records
    ])

    rr_features = np.concatenate([
        record.rr_features for record in records
    ])

    labels = np.concatenate([
        record.labels for record in records
    ])

    sample_indices = np.concatenate([
        record.sample_indices for record in records
    ])

    record_ids = np.concatenate([
        np.repeat(record.record_id, len(record.labels))
        for record in records
    ])

    channel_names = np.concatenate([
        np.repeat(record.channel_name, len(record.labels))
        for record in records
    ])

    np.savez_compressed(
        output_path,
        waveforms=waveforms,
        rr_features=rr_features,
        labels=labels,
        sample_indices=sample_indices,
        record_ids=record_ids,
        channel_names=channel_names,
        class_names=np.asarray(CLASS_NAMES),
        rr_feature_names=np.asarray([
            "previous_rr",
            "next_rr",
        ]),
    )

    print(f"\nSaved: {output_path}")
    print(f"Total heartbeats: {len(labels):,}")
    print(f"Waveform shape: {waveforms.shape}")
    print(f"RR feature shape: {rr_features.shape}")

    for label in CLASS_NAMES:
        count = np.sum(labels == label)
        print(f"Class {label}: {count:,}")


def build_dataset(
    data_dir: Path,
    output_dir: Path,
) -> None:
    """Generate benchmark and patient-independent datasets."""

    output_dir.mkdir(parents=True, exist_ok=True)

    processed_records = {}

    for record_id in ALL_RECORDS:
        result, target_count = load_and_process_record(
            record_id,
            data_dir,
        )

        processed_records[record_id] = result

        retained = len(result.labels)

        print(
            f"Record {record_id}: "
            f"{retained:,}/{target_count:,} beats retained, "
            f"{target_count - retained} excluded, "
            f"channel={result.channel_name}"
        )

    partitions = {
        "patient_train": PATIENT_DS1_RECORDS,
        "patient_test": PATIENT_DS2_RECORDS,
        "benchmark_ds1": DS1_RECORDS,
        "benchmark_ds2": DS2_RECORDS,
    }

    for name, record_ids in partitions.items():
        records = [
            processed_records[record_id]
            for record_id in record_ids
        ]

        save_partition(
            records,
            output_dir / f"{name}.npz",
        )


def main() -> None:
    build_dataset(
        data_dir=Path("data/raw"),
        output_dir=Path("data/processed"),
    )


if __name__ == "__main__":
    main()