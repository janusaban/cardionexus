from unittest.mock import patch

from cardionexus.dataset import ALL_RECORDS
from cardionexus.ingestion import (
    download_dataset,
    download_record,
)


def test_download_record(tmp_path):
    output_dir = tmp_path / "raw"

    with patch(
        "cardionexus.ingestion.wfdb.download_records"
    ) as mock_download:
        download_record("101", output_dir)

    assert output_dir.exists()

    mock_download.assert_called_once_with(
        database="mitdb",
        destination=output_dir,
        version="1.0.0",
        records=["101"],
        annotators=["atr"],
        verbose=True,
    )


def test_download_dataset(tmp_path):
    output_dir = tmp_path / "raw"

    with patch(
        "cardionexus.ingestion.wfdb.download_records"
    ) as mock_download:
        download_dataset(output_dir)

    assert output_dir.exists()

    mock_download.assert_called_once_with(
        database="mitdb",
        destination=output_dir,
        version="1.0.0",
        records=list(ALL_RECORDS),
        annotators=["atr"],
        verbose=True,
    )