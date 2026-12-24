"""CardioNexus research and inference REST API."""

import csv
import json
import math
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from cardionexus.annotations import CLASS_NAMES
from cardionexus.inference import (
    MODELS,
    STAGE_ARRAYS,
    STAGE_DIMENSIONS,
    CardioNexusInference,
)

DATASET_PATH = Path(
    "data/processed/research/benchmark_ds2.npz"
)

RESULTS_DIR = Path(
    "results/research/benchmark"
)

MODEL_DIR = Path(
    "models/research/benchmark"
)

SAMPLING_FREQUENCY = 360

R_PEAK_INDEX = 128

INFERENCE_LOCK = RLock()


ModelName = Literal[
    "logistic",
    "random_forest",
    "xgboost",
    "cnn",
]

StageName = Literal[
    "S1",
    "S2",
    "S3",
    "S4",
]

ClassName = Literal[
    "N",
    "S",
    "V",
    "F",
]


app = FastAPI(
    title="CardioNexus API",
    description=(
        "ECG heartbeat classification and "
        "inter-patient research analytics."
    ),
    version="0.1.0",
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def json_safe(value):
    """Convert NumPy objects and missing values to JSON."""

    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())

    if isinstance(value, np.generic):
        return json_safe(value.item())

    if isinstance(value, float):

        if not math.isfinite(value):
            return None

        return value

    if isinstance(value, dict):

        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            json_safe(item)
            for item in value
        ]

    return value


@lru_cache(maxsize=1)
def load_dataset():
    """Load and cache the held-out research dataset."""

    if not DATASET_PATH.is_file():

        raise HTTPException(
            status_code=503,
            detail="Research dataset is unavailable.",
        )

    with np.load(
        DATASET_PATH,
        allow_pickle=False,
    ) as data:

        dataset = {
            key: data[key]
            for key in (
                "waveforms",
                "labels",
                "record_ids",
                "beat_uids",
                "rr6",
                "context13",
                "morphology8",
                "engineered21",
                "rr6_feature_names",
                "context13_feature_names",
                "morphology8_feature_names",
                "engineered21_feature_names",
            )
        }

    return dataset


@lru_cache(maxsize=4)
def load_inference_engine(
    model: str,
    stage: str,
):
    """Cache recently used trained models."""

    try:

        return CardioNexusInference(
            family=model,
            stage=stage,
            protocol="benchmark",
            device="auto",
        )

    except FileNotFoundError as exc:

        raise HTTPException(
            status_code=503,
            detail="Requested model is unavailable.",
        ) from exc


def read_json(path):
    """Read a saved research JSON file."""

    if not path.is_file():

        raise HTTPException(
            status_code=404,
            detail="Research result not found.",
        )

    with path.open() as file:

        return json_safe(
            json.load(file)
        )


def parse_csv_value(value):
    """Convert CSV values into JSON-compatible types."""

    if value is None or value == "":
        return None

    if value == "True":
        return True

    if value == "False":
        return False

    try:

        return json_safe(
            float(value)
        )

    except (ValueError, TypeError):

        return value


def read_csv(path):
    """Read a saved research statistics table."""

    if not path.is_file():

        raise HTTPException(
            status_code=404,
            detail="Statistics file not found.",
        )

    with path.open(newline="") as file:

        return [
            {
                key: parse_csv_value(value)
                for key, value in row.items()
            }
            for row in csv.DictReader(file)
        ]


def model_available(model, stage):
    """Check whether the required model files exist."""

    if model == "cnn":

        checkpoint = MODEL_DIR / f"cnn_{stage}.pt"

        preprocessor = MODEL_DIR / (
            f"cnn_{stage}_preprocessor.joblib"
        )

        return (
            checkpoint.is_file()
            and preprocessor.is_file()
        )

    path = MODEL_DIR / (
        f"{model}_{stage}.joblib"
    )

    return path.is_file()


def validate_row_index(row_index, dataset):
    """Check whether a heartbeat exists."""

    if (
        row_index < 0
        or row_index >= len(dataset["labels"])
    ):

        raise HTTPException(
            status_code=404,
            detail="Heartbeat not found.",
        )


@app.get("/")
def root():

    return {
        "application": "CardioNexus",
        "version": "0.1.0",
        "documentation": "/docs",
        "purpose": "Research use only",
    }


@app.get("/api/health")
def health():

    available_models = sum(
        model_available(model, stage)
        for model in MODELS
        for stage in STAGE_ARRAYS
    )

    ready = (
        DATASET_PATH.is_file()
        and available_models == 16
    )

    return {
        "status": "ready" if ready else "incomplete",
        "dataset_available": DATASET_PATH.is_file(),
        "models_available": available_models,
        "expected_models": 16,
        "protocol": "benchmark",
    }


@app.get("/api/models")
def get_models():
    """List available model configurations."""

    return [
        {
            "model": model,
            "stage": stage,
            "waveform_samples": 255,
            "auxiliary_features": (
                STAGE_DIMENSIONS[stage]
            ),
            "available": model_available(
                model,
                stage,
            ),
        }
        for model in MODELS
        for stage in STAGE_ARRAYS
    ]


@app.get("/api/dataset")
def dataset_summary():
    """Return held-out dataset statistics."""

    data = load_dataset()

    labels = data["labels"]

    records = np.unique(
        data["record_ids"]
    )

    return {
        "name": "MIT-BIH Benchmark DS2",
        "protocol": "benchmark",
        "heartbeats": len(labels),
        "records": len(records),
        "waveform_length": 255,
        "sampling_frequency": SAMPLING_FREQUENCY,
        "class_distribution": {
            label: int(
                np.sum(labels == label)
            )
            for label in CLASS_NAMES
        },
    }


@app.get("/api/records")
def get_records():
    """List the available ECG test recordings."""

    data = load_dataset()

    output = []

    for record_id in np.unique(
        data["record_ids"]
    ):

        mask = (
            data["record_ids"] == record_id
        )

        labels = data["labels"][mask]

        output.append({
            "record_id": str(record_id),
            "heartbeats": len(labels),
            "class_distribution": {
                label: int(
                    np.sum(labels == label)
                )
                for label in CLASS_NAMES
            },
        })

    return output


@app.get("/api/records/{record_id}/beats")
def get_record_beats(
    record_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=500),
    label: ClassName | None = None,
):
    """List heartbeat identifiers for one recording."""

    data = load_dataset()

    record_mask = (
        data["record_ids"] == record_id
    )

    if not record_mask.any():

        raise HTTPException(
            status_code=404,
            detail="ECG recording not found.",
        )

    mask = record_mask.copy()

    if label is not None:

        mask &= (
            data["labels"] == label
        )

    indices = np.flatnonzero(mask)

    selected = indices[
        offset:offset + limit
    ]

    return {
        "record_id": record_id,
        "total": len(indices),
        "offset": offset,
        "limit": limit,
        "beats": [
            {
                "row_index": int(index),
                "beat_uid": str(
                    data["beat_uids"][index]
                ),
                "reference_label": str(
                    data["labels"][index]
                ),
            }
            for index in selected
        ],
    }


@app.get("/api/beats/{row_index}")
def get_heartbeat(row_index: int):
    """Return an actual preprocessed ECG heartbeat."""

    data = load_dataset()

    validate_row_index(
        row_index,
        data,
    )

    waveform = data["waveforms"][row_index]

    time_axis = (
        np.arange(len(waveform))
        - R_PEAK_INDEX
    ) / SAMPLING_FREQUENCY

    return json_safe({
        "row_index": row_index,
        "beat_uid": data["beat_uids"][row_index],
        "record_id": data["record_ids"][row_index],
        "reference_label": data["labels"][row_index],
        "sampling_frequency": SAMPLING_FREQUENCY,
        "r_peak_index": R_PEAK_INDEX,
        "waveform": waveform,
        "time_seconds": time_axis,
        "feature_names": {
        "rr6": data["rr6_feature_names"],
        "context13": data["context13_feature_names"],
        "morphology8": data["morphology8_feature_names"],
        "engineered21": data["engineered21_feature_names"],
},
        "features": {
            "rr6": data["rr6"][row_index],
            "context13": data["context13"][row_index],
            "morphology8": data["morphology8"][row_index],
            "engineered21": (
                data["engineered21"][row_index]
            ),
        },
    })


@app.get("/api/beats/{row_index}/predict")
def predict_heartbeat(
    row_index: int,
    model: ModelName = "cnn",
    stage: StageName = "S3",
):
    """Classify an existing research heartbeat."""

    data = load_dataset()

    validate_row_index(
        row_index,
        data,
    )

    waveforms = data["waveforms"][
        row_index:row_index + 1
    ]

    auxiliary_key = STAGE_ARRAYS[stage]

    auxiliary = (
        None
        if auxiliary_key is None
        else data[auxiliary_key][
            row_index:row_index + 1
        ]
    )

    with INFERENCE_LOCK:

        engine = load_inference_engine(
            model,
            stage,
        )

        result = engine.predict(
            waveforms,
            auxiliary,
        )

    prediction = str(
        result["predictions"][0]
    )

    reference = str(
        data["labels"][row_index]
    )

    probabilities = result["probabilities"][0]

    return {
        "model": model,
        "stage": stage,
        "row_index": row_index,
        "beat_uid": str(
            data["beat_uids"][row_index]
        ),
        "record_id": str(
            data["record_ids"][row_index]
        ),
        "prediction": prediction,
        "reference_label": reference,
        "correct": prediction == reference,
        "maximum_probability": float(
            probabilities.max()
        ),
        "probabilities": {
            label: float(probability)
            for label, probability in zip(
                CLASS_NAMES,
                probabilities,
            )
        },
    }


@app.get("/api/research/summary")
def research_summary():
    """Return held-out model comparison statistics."""

    return read_csv(
        RESULTS_DIR
        / "statistics"
        / "model_summary.csv"
    )


@app.get("/api/research/class-metrics")
def research_class_metrics():

    return read_csv(
        RESULTS_DIR
        / "statistics"
        / "class_metrics.csv"
    )


@app.get("/api/research/paired-contrasts")
def research_paired_contrasts():

    return read_csv(
        RESULTS_DIR
        / "statistics"
        / "paired_contrasts.csv"
    )


@app.get("/api/research/metrics/{model}/{stage}")
def model_metrics(
    model: ModelName,
    stage: StageName,
):
    """Return detailed held-out evaluation metrics."""

    return read_json(
        RESULTS_DIR
        / "heldout"
        / f"{model}_{stage}_metrics.json"
    )




from cardionexus.recordings import (
    router as recordings_router,
)

app.include_router(recordings_router)


from cardionexus.explainability import (
    explain_heartbeat,
)


@app.get("/api/beats/{row_index}/explain")
def explain_prediction(
    row_index: int,
    model: ModelName = "cnn",
    stage: StageName = "S3",
):
    """Explain a model prediction using local input perturbation."""

    data = load_dataset()

    validate_row_index(
        row_index,
        data,
    )

    waveform = data["waveforms"][
        row_index
    ]

    auxiliary_key = STAGE_ARRAYS[
        stage
    ]

    if auxiliary_key is None:

        auxiliary_features = None
        auxiliary_names = []

    else:

        auxiliary_features = data[
            auxiliary_key
        ][row_index]

        auxiliary_names = data[
            f"{auxiliary_key}_feature_names"
        ].tolist()

    with INFERENCE_LOCK:

        engine = load_inference_engine(
            model,
            stage,
        )

        explanation = explain_heartbeat(
            engine,
            waveform,
            auxiliary_features,
            auxiliary_names,
        )

    return json_safe({
        "row_index": row_index,
        "beat_uid": data["beat_uids"][row_index],
        "record_id": data["record_ids"][row_index],
        "reference_label": data["labels"][row_index],
        **explanation,
    })




from cardionexus.exports import (
    router as exports_router,
)

app.include_router(exports_router)


from cardionexus.agent_api import (
    router as agent_router,
)

app.include_router(agent_router)