"""ECG data validation utilities."""

from pathlib import Path

import numpy as np
import wfdb

from cardionexus.dataset import ALL_RECORDS


def validate_record(record_id: str, data_dir: Path) -> dict:
    """Validate a MIT-BIH ECG recording."""

    record_path = data_dir / record_id

    record = wfdb.read_record(
        str(record_path),
        layout="uniform",
        kind="physical",
    )

    annotations = wfdb.read_annotations(
        str(record_path) + ".atr"
    )

    signal = record.signals.values
    annotation_samples = annotations.sample_indices

    if record.metadata.fs != 360:
        raise ValueError("Unexpected ECG sampling frequency.")

    if signal.ndim != 2 or signal.size == 0:
        raise ValueError("Invalid ECG signal dimensions.")

    if not np.isfinite(signal).all():
        raise ValueError("ECG contains missing or infinite values.")

    if len(annotation_samples) == 0:
        raise ValueError("No ECG annotations found.")

    if np.any(annotation_samples < 0) or np.any(
        annotation_samples >= signal.shape[0]
    ):
        raise ValueError("Annotations outside signal boundaries.")

    return {
        "record_id": record_id,
        "sampling_frequency": record.metadata.fs,
        "number_of_samples": signal.shape[0],
        "number_of_channels": signal.shape[1],
        "number_of_annotations": len(annotation_samples),
        "validation_status": "passed",
    }


def validate_dataset(data_dir: Path) -> list[dict]:
    """Validate all MIT-BIH benchmark recordings."""

    results = []

    for record_id in ALL_RECORDS:
        try:
            result = validate_record(record_id, data_dir)
        except (ValueError, OSError) as exc:
            raise ValueError(
                f"Record {record_id} failed validation: {exc}"
            ) from exc

        results.append(result)

    return results


def main() -> None:
    results = validate_dataset(Path("data/raw"))

    for result in results:
        print(
            f"Record {result['record_id']}: "
            f"{result['validation_status'].upper()}"
        )

    print(f"\nValidated {len(results)} recordings.")

    total_samples = sum(
        result["number_of_samples"] for result in results
    )

    print(f"Total samples per channel: {total_samples:,}")


if __name__ == "__main__":
    main()
