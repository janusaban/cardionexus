"""MIT-BIH benchmark dataset configuration."""

DS1_RECORDS = (
    "101", "106", "108", "109", "112", "114",
    "115", "116", "118", "119", "122", "124",
    "201", "203", "205", "207", "208", "209",
    "215", "220", "223", "230",
)

DS2_RECORDS = (
    "100", "103", "105", "111", "113", "117",
    "121", "123", "200", "202", "210", "212",
    "213", "214", "219", "221", "222", "228",
    "231", "232", "233", "234",
)

ALL_RECORDS = DS1_RECORDS + DS2_RECORDS

# Strict patient-independent evaluation.
# Records 201 and 202 belong to the same subject.
PATIENT_DS1_RECORDS = tuple(
    record for record in DS1_RECORDS
    if record != "201"
)

PATIENT_DS2_RECORDS = DS2_RECORDS + ("201",)
