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

def test_patient_independent_split():
    from cardionexus.dataset import (
        ALL_RECORDS,
        PATIENT_DS1_RECORDS,
        PATIENT_DS2_RECORDS,
    )

    train = set(PATIENT_DS1_RECORDS)
    test = set(PATIENT_DS2_RECORDS)

    assert len(train) == 21
    assert len(test) == 23
    assert train.isdisjoint(test)
    assert train | test == set(ALL_RECORDS)
    assert {"201", "202"}.issubset(test)
