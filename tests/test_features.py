import numpy as np
import pytest

from cardionexus.features import compute_rr_intervals


def test_rr_intervals():
    samples = np.array([100, 460, 1000])
    symbols = ["N", "V", "N"]

    previous, following = compute_rr_intervals(samples, symbols)

    np.testing.assert_allclose(
        previous, [np.nan, 1.0, 1.5], equal_nan=True
    )

    np.testing.assert_allclose(
        following, [1.0, 1.5, np.nan], equal_nan=True
    )


def test_rr_includes_excluded_beats():
    samples = np.array([100, 280, 460])
    symbols = ["N", "Q", "V"]

    previous, following = compute_rr_intervals(samples, symbols)

    assert previous[2] == pytest.approx(0.5)
    assert following[0] == pytest.approx(0.5)


def test_rr_ignores_nonbeat_annotations():
    samples = np.array([100, 280, 460])
    symbols = ["N", "+", "V"]

    previous, following = compute_rr_intervals(samples, symbols)

    assert previous[2] == pytest.approx(1.0)
    assert following[0] == pytest.approx(1.0)
    assert np.isnan(previous[1])
    assert np.isnan(following[1])

@pytest.mark.parametrize(
    "samples, symbols",
    [
        ([100, 200], ["N"]),
        ([[100, 200]], [["N", "V"]]),
    ],
)
def test_invalid_annotation_dimensions(samples, symbols):
    with pytest.raises(ValueError, match="annotation dimensions"):
        compute_rr_intervals(np.array(samples), symbols)


@pytest.mark.parametrize("fs", [0, -360, np.nan, np.inf])
def test_invalid_sampling_frequency(fs):
    samples = np.array([100, 460])
    symbols = ["N", "V"]

    with pytest.raises(ValueError, match="sampling frequency"):
        compute_rr_intervals(samples, symbols, fs=fs)


@pytest.mark.parametrize("invalid_sample", [-1, np.nan, np.inf])
def test_invalid_annotation_samples(invalid_sample):
    samples = np.array([invalid_sample, 460])
    symbols = ["N", "V"]

    with pytest.raises(ValueError, match="annotation samples"):
        compute_rr_intervals(samples, symbols)


@pytest.mark.parametrize(
    "samples",
    [
        [100, 100],
        [460, 100],
    ],
)
def test_non_increasing_beat_samples(samples):
    symbols = ["N", "V"]

    with pytest.raises(ValueError, match="strictly increasing"):
        compute_rr_intervals(np.array(samples), symbols)


@pytest.mark.parametrize(
    "samples, symbols",
    [
        ([], []),
        ([100], ["N"]),
        ([100], ["+"]),
    ],
)
def test_insufficient_beats(samples, symbols):
    previous, following = compute_rr_intervals(
        np.array(samples), symbols
    )

    assert len(previous) == len(samples)
    assert len(following) == len(samples)
    assert np.isnan(previous).all()
    assert np.isnan(following).all()


def test_rr_context_values():
    from cardionexus.features import compute_rr_context

    samples = np.array([
        0, 100, 360, 1080, 2160, 2880, 3240,
    ])

    symbols = ["N", "+", "N", "Q", "N", "V", "N"]

    rr6, rhythm3 = compute_rr_context(
        samples,
        symbols,
    )

    assert rr6.shape == (7, 6)
    assert rhythm3.shape == (7, 3)

    np.testing.assert_allclose(
        rr6[5],
        [2.0, 1.0, 2.0, 1.0, 0.5, 2.0],
    )

    expected_std = np.std([1.0, 2.0, 3.0])

    np.testing.assert_allclose(
        rhythm3[5],
        [2.0, expected_std, expected_std / 2.0],
    )

    assert np.isnan(rr6[1]).all()
    assert np.isnan(rhythm3[1]).all()


def test_rr_context_insufficient_history():
    from cardionexus.features import compute_rr_context

    samples = np.array([100, 460, 820])
    symbols = ["N", "N", "V"]

    rr6, rhythm3 = compute_rr_context(
        samples,
        symbols,
    )

    assert np.isnan(rr6[:, 2:5]).all()
    assert np.isnan(rhythm3).all()

    assert rr6[1, 0] == pytest.approx(1.0)
    assert rr6[1, 1] == pytest.approx(1.0)
    assert rr6[1, 5] == pytest.approx(1.0)


def test_rr_history_window():
    from cardionexus.features import compute_rr_context

    intervals = np.arange(1, 15)

    samples = np.concatenate([
        [0],
        np.cumsum(intervals * 360),
    ])

    symbols = ["N"] * len(samples)

    rr6, rhythm3 = compute_rr_context(
        samples,
        symbols,
    )

    expected_history = np.arange(2, 12)

    assert rr6[12, 2] == pytest.approx(
        np.median(expected_history)
    )

    assert rhythm3[12, 0] == pytest.approx(
        np.mean(expected_history)
    )

    assert rhythm3[12, 1] == pytest.approx(
        np.std(expected_history)
    )


def test_rr_context_empty_annotations():
    from cardionexus.features import compute_rr_context

    rr6, rhythm3 = compute_rr_context(
        np.array([]),
        [],
    )

    assert rr6.shape == (0, 6)
    assert rhythm3.shape == (0, 3)

def test_morphology_similarity():
    from cardionexus.features import (
        morphology_correlation,
        morphology_distance,
    )

    beat = np.linspace(-1, 1, 255)

    assert morphology_correlation(
        beat, beat
    ) == pytest.approx(1.0)

    assert morphology_distance(
        beat, beat
    ) == pytest.approx(0.0)

    assert morphology_correlation(
        beat, -beat
    ) == pytest.approx(-1.0)

    expected_distance = np.sqrt(
        np.mean((2 * beat) ** 2)
    )

    assert morphology_distance(
        beat, -beat
    ) == pytest.approx(expected_distance)


def test_invalid_morphology_comparison():
    from cardionexus.features import (
        morphology_correlation,
        morphology_distance,
    )

    beat = np.linspace(-1, 1, 255)
    constant_beat = np.zeros(255)
    short_beat = np.zeros(100)

    assert np.isnan(
        morphology_correlation(beat, None)
    )

    assert np.isnan(
        morphology_distance(beat, None)
    )

    assert np.isnan(
        morphology_correlation(beat, short_beat)
    )

    assert np.isnan(
        morphology_distance(beat, short_beat)
    )

    assert np.isnan(
        morphology_correlation(beat, constant_beat)
    )


def test_morphology_context():
    from cardionexus.features import (
        compute_morphology_context,
    )

    beat = np.linspace(-1, 1, 255, dtype=np.float32)

    windows = [beat, beat, beat, -beat]

    features = compute_morphology_context(windows)

    assert features.shape == (4, 4)
    assert np.isnan(features[0]).all()

    assert features[1, 0] == pytest.approx(1.0)
    assert features[1, 1] == pytest.approx(0.0)

    assert np.isnan(features[1, 2:]).all()

    assert features[3, 0] == pytest.approx(-1.0)
    assert features[3, 2] == pytest.approx(-1.0)


def test_morphology_history_window():
    from cardionexus.features import (
        compute_morphology_context,
    )

    beat = np.linspace(-1, 1, 255, dtype=np.float32)

    windows = [
        -beat,
        -beat,
        beat,
        beat,
        beat,
        -beat,
        -beat,
        beat,
    ]

    features = compute_morphology_context(windows)

    assert features[7, 0] == pytest.approx(-1.0)
    assert features[7, 2] == pytest.approx(1.0)
    assert features[7, 3] == pytest.approx(0.0)


def test_morphology_missing_windows():
    from cardionexus.features import (
        compute_morphology_context,
    )

    beat = np.linspace(-1, 1, 255, dtype=np.float32)

    windows = [
        beat,
        None,
        beat,
        beat,
        beat,
    ]

    features = compute_morphology_context(windows)

    assert np.isnan(features[1]).all()
    assert np.isnan(features[2]).all()

    assert features[4, 2] == pytest.approx(1.0)
    assert features[4, 3] == pytest.approx(0.0)


def test_empty_morphology_context():
    from cardionexus.features import (
        compute_morphology_context,
    )

    features = compute_morphology_context([])

    assert features.shape == (0, 4)


def test_morphology8_features():
    from scipy.stats import kurtosis

    from cardionexus.features import (
        extract_morphology8_features,
    )

    beat = np.linspace(-1, 1, 255, dtype=np.float32)

    features = extract_morphology8_features(
        beat.reshape(1, -1)
    )

    step = 2 / 254

    expected = [
        -1.0,
        1.0,
        2.0,
        np.mean(np.abs(beat)),
        0.0,
        kurtosis(beat, fisher=True, bias=False),
        step,
        step,
    ]

    assert features.shape == (1, 8)
    assert features.dtype == np.float32

    np.testing.assert_allclose(
        features[0],
        expected,
        rtol=1e-5,
        atol=1e-6,
    )


def test_constant_morphology_features():
    from cardionexus.features import (
        extract_morphology8_features,
    )

    features = extract_morphology8_features(
        np.zeros((1, 255))
    )

    assert np.isnan(features[0, 4])
    assert np.isnan(features[0, 5])

    np.testing.assert_allclose(
        features[0, [0, 1, 2, 3, 6, 7]],
        0,
    )


@pytest.mark.parametrize(
    "shape",
    [
        (255,),
        (5, 254),
        (2, 255, 1),
    ],
)
def test_invalid_morphology_dimensions(shape):
    from cardionexus.features import (
        extract_morphology8_features,
    )

    with pytest.raises(ValueError, match="heartbeat dimensions"):
        extract_morphology8_features(
            np.zeros(shape)
        )


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_invalid_morphology_values(invalid_value):
    from cardionexus.features import (
        extract_morphology8_features,
    )

    beats = np.zeros((1, 255))
    beats[0, 100] = invalid_value

    with pytest.raises(ValueError, match="invalid values"):
        extract_morphology8_features(beats)


def test_empty_morphology8_features():
    from cardionexus.features import (
        extract_morphology8_features,
    )

    features = extract_morphology8_features(
        np.empty((0, 255))
    )

    assert features.shape == (0, 8)


def test_engineered21_feature_names():
    from cardionexus.features import (
        CONTEXT_FEATURE_NAMES,
        ENGINEERED21_FEATURE_NAMES,
        MORPH_CONTEXT_FEATURE_NAMES,
        MORPHOLOGY8_FEATURE_NAMES,
        RHYTHM_FEATURE_NAMES,
        RR_FEATURE_NAMES,
    )

    assert len(RR_FEATURE_NAMES) == 6
    assert len(RHYTHM_FEATURE_NAMES) == 3
    assert len(MORPH_CONTEXT_FEATURE_NAMES) == 4
    assert len(MORPHOLOGY8_FEATURE_NAMES) == 8
    assert len(CONTEXT_FEATURE_NAMES) == 13
    assert len(ENGINEERED21_FEATURE_NAMES) == 21
    assert len(set(ENGINEERED21_FEATURE_NAMES)) == 21