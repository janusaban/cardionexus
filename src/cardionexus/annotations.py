"""ECG heartbeat annotation mapping."""

AAMI_MAP = {
    # Normal-type beats
    "N": "N",
    "L": "N",
    "R": "N",
    "e": "N",
    "j": "N",

    # Supraventricular ectopic beats
    "A": "S",
    "a": "S",
    "J": "S",
    "S": "S",

    # Ventricular ectopic beats
    "V": "V",
    "E": "V",

    # Fusion beats
    "F": "F",
}

CLASS_NAMES = ("N", "S", "V", "F")

RR_BEAT_SYMBOLS = set(AAMI_MAP) | {
    "B",
    "r",
    "n",
    "/",
    "f",
    "Q",
    "?",
}