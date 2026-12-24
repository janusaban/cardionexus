"""Integration tests for ECG model explainability."""

from itertools import pairwise

import numpy as np
import pytest
from fastapi.testclient import TestClient

from cardionexus.api import app

client = TestClient(app)


MODELS = [
    "logistic",
    "random_forest",
    "xgboost",
    "cnn",
]


STAGE_DIMENSIONS = {
    "S1": 0,
    "S2": 6,
    "S3": 13,
    "S4": 21,
}


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("stage", list(STAGE_DIMENSIONS))
def test_model_explanation(model, stage):

    response = client.get(
        "/api/beats/50/explain",
        params={
            "model": model,
            "stage": stage,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["model"] == model
    assert data["stage"] == stage

    assert data["prediction"] in (
        "N", "S", "V", "F"
    )

    assert data["method"] == (
        "local_input_perturbation"
    )

    original_probability = data[
        "original_probability"
    ]

    assert 0 <= original_probability <= 1

    regions = data["waveform_importance"]

    features = data["auxiliary_importance"]

    expected_features = STAGE_DIMENSIONS[
        stage
    ]

    assert len(regions) == 15

    assert len(features) == expected_features

    assert data["perturbations_evaluated"] == (
        15 + expected_features
    )

    assert regions[0]["start_sample"] == 0

    assert regions[-1][
        "end_sample_exclusive"
    ] == 255

    for current, following in pairwise(regions):

        assert current[
            "end_sample_exclusive"
        ] == following["start_sample"]

    for item in regions + features:

        changed_probability = item[
            "perturbed_probability"
        ]

        importance = item["importance"]

        assert 0 <= changed_probability <= 1

        assert importance == pytest.approx(
            original_probability - changed_probability
        )

        assert item[
            "absolute_importance"
        ] == pytest.approx(
            abs(importance)
        )

    magnitudes = [
        feature["absolute_importance"]
        for feature in features
    ]

    assert magnitudes == sorted(
        magnitudes,
        reverse=True,
    )

    prediction_response = client.get(
        "/api/beats/50/predict",
        params={
            "model": model,
            "stage": stage,
        },
    )

    assert prediction_response.status_code == 200

    prediction = prediction_response.json()

    assert data["beat_uid"] == prediction["beat_uid"]

    assert data["prediction"] == prediction["prediction"]

    np.testing.assert_allclose(

        original_probability,

        prediction["probabilities"][
            data["prediction"]
        ],

        atol=1e-5,

        rtol=1e-5,

    )


def test_named_features():

    response = client.get(
        "/api/beats/0"
    )

    assert response.status_code == 200

    data = response.json()

    expected_dimensions = {
        "rr6": 6,
        "context13": 13,
        "morphology8": 8,
        "engineered21": 21,
    }

    for feature_group, dimension in (
        expected_dimensions.items()
    ):

        names = data["feature_names"][
            feature_group
        ]

        values = data["features"][
            feature_group
        ]

        assert len(names) == dimension

        assert len(values) == dimension

        assert len(set(names)) == dimension

        assert all(
            isinstance(name, str) and name
            for name in names
        )


def test_missing_feature_baseline():

    response = client.get(
        "/api/beats/0/explain",
        params={
            "model": "cnn",
            "stage": "S3",
        },
    )

    assert response.status_code == 200

    data = response.json()

    missing_features = [

        feature

        for feature in data[
            "auxiliary_importance"
        ]

        if feature["original_value"] is None

    ]

    assert len(missing_features) > 0

    for feature in missing_features:

        assert np.isfinite(
            feature["replacement_value"]
        )

        assert feature["importance"] == (
            pytest.approx(
                0.0,
                abs=1e-5,
            )
        )


@pytest.mark.parametrize(
    "path,params,expected_status",
    [
        (
            "/api/beats/-1/explain",
            {},
            404,
        ),
        (
            "/api/beats/0/explain",
            {"model": "unknown"},
            422,
        ),
        (
            "/api/beats/0/explain",
            {"stage": "S5"},
            422,
        ),
    ],
)
def test_invalid_explanation_request(
    path,
    params,
    expected_status,
):

    response = client.get(
        path,
        params=params,
    )

    assert response.status_code == (
        expected_status
    )