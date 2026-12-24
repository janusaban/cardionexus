"""Downloadable research artifacts for CardioNexus."""

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from cardionexus.inference import MODELS, STAGE_ARRAYS

RESULTS_DIR = Path("results/research/benchmark")


router = APIRouter(
    prefix="/api/exports",
    tags=["Research exports"],
)


def build_export_registry():
    """Register permitted research outputs."""

    registry = {}

    statistics_files = {
        "model_summary": "Model performance summary",
        "class_metrics": "Per-class classification metrics",
        "paired_contrasts": "Paired statistical contrasts",
        "matched_recall": "Matched-recall analysis",
        "record_class_metrics": "Recording-level metrics",
        "leave_one_record_out": "Leave-one-record-out analysis",
    }

    for name, label in statistics_files.items():

        registry[name] = {
            "label": label,
            "category": "statistics",
            "format": "csv",
            "path": RESULTS_DIR / "statistics" / f"{name}.csv",
            "media_type": "text/csv",
        }

    figures = {
        "figure_1_macro_f1_stages": "Macro F1 across feature stages",
        "figure_2_class_f1": "Class-specific F1 scores",
        "figure_3_operating_points": "Precision-recall operating points",
        "figure_4_precision_recall": "Precision-recall curves",
        "figure_5_bootstrap_intervals": "Bootstrap confidence intervals",
        "figure_6_paired_contrasts": "Paired performance contrasts",
        "figure_7_confusion_matrices": "Confusion matrices",
    }

    for name, label in figures.items():

        for extension in ("png", "pdf"):

            artifact_id = f"{name}_{extension}"

            registry[artifact_id] = {
                "label": label,
                "category": "figures",
                "format": extension,
                "path": (
                    RESULTS_DIR
                    / "figures"
                    / f"{name}.{extension}"
                ),
                "media_type": (
                    "image/png"
                    if extension == "png"
                    else "application/pdf"
                ),
            }

    for model in MODELS:

        for stage in STAGE_ARRAYS:

            prediction_id = f"{model}_{stage}_predictions"

            registry[prediction_id] = {
                "label": f"{model.upper()} {stage} predictions",
                "category": "predictions",
                "format": "csv",
                "path": (
                    RESULTS_DIR
                    / "heldout"
                    / f"{prediction_id}.csv"
                ),
                "media_type": "text/csv",
            }

            metrics_id = f"{model}_{stage}_metrics"

            registry[metrics_id] = {
                "label": f"{model.upper()} {stage} metrics",
                "category": "metrics",
                "format": "json",
                "path": (
                    RESULTS_DIR
                    / "heldout"
                    / f"{metrics_id}.json"
                ),
                "media_type": "application/json",
            }

    return registry


EXPORT_REGISTRY = build_export_registry()


@router.get("")
def list_exports():
    """List downloadable research artifacts."""

    output = []

    for artifact_id, artifact in EXPORT_REGISTRY.items():

        path = artifact["path"]

        available = path.is_file()

        output.append({
            "id": artifact_id,
            "label": artifact["label"],
            "category": artifact["category"],
            "format": artifact["format"],
            "filename": path.name,
            "available": available,
            "size_bytes": (
                path.stat().st_size
                if available
                else None
            ),
            "download_url": f"/api/exports/{artifact_id}",
        })

    return output


@router.get("/{artifact_id}")
def download_export(artifact_id: str):
    """Download a registered research artifact."""

    artifact = EXPORT_REGISTRY.get(artifact_id)

    if artifact is None:

        raise HTTPException(
            status_code=404,
            detail="Unknown research artifact.",
        )

    path = artifact["path"]

    if not path.is_file():

        raise HTTPException(
            status_code=404,
            detail="Research artifact unavailable.",
        )

    return FileResponse(
        path=path,
        filename=path.name,
        media_type=artifact["media_type"],
    )