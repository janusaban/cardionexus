from cardionexus.annotations import (
    AAMI_MAP,
    CLASS_NAMES,
    RR_BEAT_SYMBOLS,
)


def test_class_names():
    assert CLASS_NAMES == ("N", "S", "V", "F")


def test_annotation_mapping():
    assert AAMI_MAP == {
        "N": "N",
        "L": "N",
        "R": "N",
        "e": "N",
        "j": "N",
        "A": "S",
        "a": "S",
        "J": "S",
        "S": "S",
        "V": "V",
        "E": "V",
        "F": "F",
    }


def test_rr_includes_target_beats():
    assert set(AAMI_MAP).issubset(RR_BEAT_SYMBOLS)


def test_rr_includes_excluded_beats():
    excluded_beats = {
        "B", "r", "n", "/", "f", "Q", "?"
    }

    assert excluded_beats.issubset(RR_BEAT_SYMBOLS)
    assert excluded_beats.isdisjoint(AAMI_MAP)