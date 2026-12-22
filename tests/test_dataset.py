from cardionexus.dataset import (
    ALL_RECORDS,
    DS1_RECORDS,
    DS2_RECORDS,
)


def test_dataset_sizes():
    assert len(DS1_RECORDS) == 22
    assert len(DS2_RECORDS) == 22
    assert len(ALL_RECORDS) == 44


def test_no_record_overlap():
    assert set(DS1_RECORDS).isdisjoint(DS2_RECORDS)


def test_unique_records():
    assert len(set(ALL_RECORDS)) == 44