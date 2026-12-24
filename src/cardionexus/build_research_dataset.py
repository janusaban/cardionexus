"""Generate canonical datasets for research reproduction."""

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
from cardionexus.features import (
    CONTEXT_FEATURE_NAMES,
    ENGINEERED21_FEATURE_NAMES,
    MORPHOLOGY8_FEATURE_NAMES,
    RR_FEATURE_NAMES,
)
from cardionexus.pipeline import (
    ResearchProcessedRecord,
    process_research_record,
)

ARRAY_FIELDS = (
    "waveforms",
    "rr6",
    "context13",
    "morphology8",
    "engineered21",
    "labels",
    "sample_indices",
    "annotation_indices",
    "rr_positions",
    "annotation_symbols",
    "beat_uids",
)


def load_research_record(
    record_id: str,
    data_dir: Path,
) -> tuple[ResearchProcessedRecord, int]:
    """Load and process one record using the research pipeline."""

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
        symbol in AAMI_MAP
        for symbol in symbols
    )

    result = process_research_record(
        record_id=record_id,
        signal=record.signals.values,
        channel_names=channel_names,
        sample_indices=annotations.sample_indices,
        symbols=symbols,
        fs=record.metadata.fs,
    )

    return result, target_count


def save_research_partition(
    records: list[ResearchProcessedRecord],
    output_path: Path,
) -> None:
    """Save aligned waveforms, features and metadata."""

    arrays = {
        field: np.concatenate([
            getattr(record, field)
            for record in records
        ])
        for field in ARRAY_FIELDS
    }

    arrays["record_ids"] = np.concatenate([
        np.repeat(
            record.record_id,
            len(record.labels),
        )
        for record in records
    ])

    arrays["channel_names"] = np.concatenate([
        np.repeat(
            record.channel_name,
            len(record.labels),
        )
        for record in records
    ])

    arrays["class_names"] = np.asarray(CLASS_NAMES)

    arrays["rr6_feature_names"] = np.asarray(
        RR_FEATURE_NAMES
    )

    arrays["context13_feature_names"] = np.asarray(
        CONTEXT_FEATURE_NAMES
    )

    arrays["morphology8_feature_names"] = np.asarray(
        MORPHOLOGY8_FEATURE_NAMES
    )

    arrays["engineered21_feature_names"] = np.asarray(
        ENGINEERED21_FEATURE_NAMES
    )

    np.savez_compressed(
        output_path,
        **arrays,
    )

    labels = arrays["labels"]

    print(f"\nSaved: {output_path}")
    print(f"Total heartbeats: {len(labels):,}")

    print("ECG:", arrays["waveforms"].shape)
    print("RR6:", arrays["rr6"].shape)
    print("Context13:", arrays["context13"].shape)
    print("Morphology8:", arrays["morphology8"].shape)
    print("Engineered21:", arrays["engineered21"].shape)

    print(
        "Missing engineered feature values:",
        np.isnan(arrays["engineered21"]).sum(),
    )

    for label in CLASS_NAMES:
        count = np.sum(labels == label)

        print(f"Class {label}: {count:,}")


def build_research_dataset(
    data_dir: Path,
    output_dir: Path,
) -> None:
    """Build all research and strict patient-independent datasets."""

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    processed_records = {}

    for record_id in ALL_RECORDS:

        result, target_count = load_research_record(
            record_id,
            data_dir,
        )

        processed_records[record_id] = result

        retained = len(result.labels)

        print(
            f"Record {record_id}: "
            f"{retained:,}/{target_count:,} beats retained, "
            f"{target_count - retained} excluded"
        )

    partitions = {
        "benchmark_ds1": DS1_RECORDS,
        "benchmark_ds2": DS2_RECORDS,
        "patient_train": PATIENT_DS1_RECORDS,
        "patient_test": PATIENT_DS2_RECORDS,
    }

    for name, record_ids in partitions.items():

        records = [
            processed_records[record_id]
            for record_id in record_ids
        ]

        save_research_partition(
            records,
            output_dir / f"{name}.npz",
        )


def main():
    build_research_dataset(
        data_dir=Path("data/raw"),
        output_dir=Path("data/processed/research"),
    )


if __name__ == "__main__":
    main()