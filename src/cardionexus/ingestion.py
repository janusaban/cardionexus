"""Data ingestion utilities for MIT-BIH ECG recordings."""

from pathlib import Path

import wfdb

from cardionexus.dataset import ALL_RECORDS


def download_record(record_id: str, output_dir: Path) -> None:
    """Download a single ECG recording."""

    output_dir.mkdir(parents=True, exist_ok=True)

    wfdb.download_records(
        database="mitdb",
        destination=output_dir,
        version="1.0.0",
        records=[record_id],
        annotators=["atr"],
        verbose=True,
    )


def download_dataset(output_dir: Path) -> None:
    """Download all 44 benchmark recordings."""

    output_dir.mkdir(parents=True, exist_ok=True)

    wfdb.download_records(
        database="mitdb",
        destination=output_dir,
        version="1.0.0",
        records=list(ALL_RECORDS),
        annotators=["atr"],
        verbose=True,
    )


if __name__ == "__main__":
    download_dataset(Path("data/raw"))