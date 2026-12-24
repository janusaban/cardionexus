"""Local perturbation-based ECG model explanations."""

import numpy as np

from cardionexus.annotations import CLASS_NAMES

WAVEFORM_LENGTH = 255

R_PEAK_INDEX = 128

SAMPLING_FREQUENCY = 360

OCCLUSION_WINDOW = 17


def get_auxiliary_baseline(engine):
    """Return training-derived auxiliary feature medians."""

    if engine.num_aux_features == 0:

        return np.empty(
            0,
            dtype=np.float32,
        )

    if engine.family == "cnn":

        medians = engine.imputer.statistics_

    else:

        imputer = engine.model.named_steps[
            "imputer"
        ]

        medians = imputer.statistics_[
            WAVEFORM_LENGTH:
        ]

    medians = np.asarray(
        medians,
        dtype=np.float32,
    )

    if medians.shape != (
        engine.num_aux_features,
    ):

        raise ValueError(
            "Auxiliary baseline dimensions mismatch."
        )

    if not np.isfinite(medians).all():

        raise ValueError(
            "Invalid training feature medians."
        )

    return medians


def explain_heartbeat(
    engine,
    waveform,
    auxiliary_features=None,
    auxiliary_names=None,
):
    """Explain an ECG prediction using local input perturbation."""

    waveform = np.asarray(
        waveform,
        dtype=np.float32,
    )

    if waveform.shape != (WAVEFORM_LENGTH,):

        raise ValueError(
            "Expected a 255-sample waveform."
        )

    if not np.isfinite(waveform).all():

        raise ValueError(
            "Invalid waveform values."
        )

    if auxiliary_features is None:

        auxiliary_features = np.empty(
            0,
            dtype=np.float32,
        )

    auxiliary_features = np.asarray(
        auxiliary_features,
        dtype=np.float32,
    )

    if auxiliary_features.shape != (
        engine.num_aux_features,
    ):

        raise ValueError(
            "Invalid auxiliary feature dimensions."
        )

    if auxiliary_names is None:

        auxiliary_names = [
            f"Feature {index + 1}"
            for index in range(
                engine.num_aux_features
            )
        ]

    if len(auxiliary_names) != (
        engine.num_aux_features
    ):

        raise ValueError(
            "Feature name count mismatch."
        )

    baselines = get_auxiliary_baseline(
        engine
    )

    waveform_variants = [
        waveform.copy()
    ]

    auxiliary_variants = [
        auxiliary_features.copy()
    ]

    waveform_regions = []

    # Perturb one waveform region at a time.

    for start in range(
        0,
        WAVEFORM_LENGTH,
        OCCLUSION_WINDOW,
    ):

        end = min(
            start + OCCLUSION_WINDOW,
            WAVEFORM_LENGTH,
        )

        changed_waveform = waveform.copy()

        changed_waveform[start:end] = 0.0

        waveform_variants.append(
            changed_waveform
        )

        auxiliary_variants.append(
            auxiliary_features.copy()
        )

        waveform_regions.append(
            (start, end)
        )

    # Perturb one engineered feature at a time.

    for index in range(
        engine.num_aux_features
    ):

        changed_auxiliary = (
            auxiliary_features.copy()
        )

        changed_auxiliary[index] = (
            baselines[index]
        )

        waveform_variants.append(
            waveform.copy()
        )

        auxiliary_variants.append(
            changed_auxiliary
        )

    result = engine.predict(

        np.asarray(
            waveform_variants,
            dtype=np.float32,
        ),

        np.asarray(
            auxiliary_variants,
            dtype=np.float32,
        ),

    )

    prediction = str(
        result["predictions"][0]
    )

    class_index = CLASS_NAMES.index(
        prediction
    )

    probabilities = result[
        "probabilities"
    ]

    original_probability = float(
        probabilities[0, class_index]
    )

    waveform_explanations = []

    for index, (start, end) in enumerate(
        waveform_regions,
        start=1,
    ):

        changed_probability = float(
            probabilities[index, class_index]
        )

        importance = (
            original_probability
            - changed_probability
        )

        waveform_explanations.append({

            "start_sample": start,

            "end_sample_exclusive": end,

            "start_ms": (
                (start - R_PEAK_INDEX)
                / SAMPLING_FREQUENCY
                * 1000
            ),

            "end_ms": (
                (end - 1 - R_PEAK_INDEX)
                / SAMPLING_FREQUENCY
                * 1000
            ),

            "perturbed_probability": (
                changed_probability
            ),

            "importance": importance,

            "absolute_importance": abs(
                importance
            ),

        })

    auxiliary_explanations = []

    offset = 1 + len(
        waveform_regions
    )

    for index, name in enumerate(
        auxiliary_names
    ):

        changed_probability = float(
            probabilities[
                offset + index,
                class_index,
            ]
        )

        importance = (
            original_probability
            - changed_probability
        )

        value = float(
            auxiliary_features[index]
        )

        auxiliary_explanations.append({

            "feature": str(name),

            "original_value": (
                value
                if np.isfinite(value)
                else None
            ),

            "replacement_value": float(
                baselines[index]
            ),

            "perturbed_probability": (
                changed_probability
            ),

            "importance": importance,

            "absolute_importance": abs(
                importance
            ),

        })

    auxiliary_explanations.sort(
        key=lambda row: row[
            "absolute_importance"
        ],
        reverse=True,
    )

    return {

        "model": engine.family,

        "stage": engine.stage,

        "prediction": prediction,

        "original_probability": (
            original_probability
        ),

        "method": "local_input_perturbation",

        "waveform_baseline": 0.0,

        "waveform_window_samples": (
            OCCLUSION_WINDOW
        ),

        "waveform_importance": (
            waveform_explanations
        ),

        "auxiliary_importance": (
            auxiliary_explanations
        ),

        "perturbations_evaluated": (
            len(waveform_variants) - 1
        ),

    }