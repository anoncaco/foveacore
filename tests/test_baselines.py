"""REQ-P0-08 기준선 경계 테스트 (D11.md TC-U-13)."""

import hashlib

import numpy as np
import pytest

from foveacore.baselines._distance import euclidean_distance
from foveacore.baselines.hog_knn import HOGKNNBaseline
from foveacore.baselines.pixel_knn import PixelKNNBaseline
from foveacore.core.contracts import BlindSample, make_image_provenance


def _sample(sample_id: str, image: np.ndarray) -> BlindSample:
    """28×28 기준선 테스트 샘플을 생성한다."""
    return BlindSample(
        sample_id=sample_id,
        image=image,
        stroke_clue_available=True,
        provenance=make_image_provenance(
            original_hw=(28, 28),
            processed_hw=(28, 28),
            preprocess_profile_id="mnist-f3-v1",
            image_sha256=hashlib.sha256(sample_id.encode()).hexdigest(),
        ),
    )


@pytest.mark.parametrize(
    ("baseline_cls", "feature_size"),
    [
        pytest.param(PixelKNNBaseline, 784, id="B0-pixel"),
        pytest.param(HOGKNNBaseline, 1296, id="B1-hog"),
    ],
)
def test_tc_u_13_zero_vector_pair_distance_is_zero(baseline_cls, feature_size):
    """D11 TC-U-13: B0/B1의 영 특징 벡터 쌍 거리는 0.0이다."""
    assert euclidean_distance(np.zeros(feature_size), np.zeros(feature_size)) == 0.0

    blank = np.zeros((28, 28), dtype=np.float32)
    baseline = baseline_cls().fit(
        [(_sample("zero-first", blank), 4), (_sample("zero-second", blank), 2)]
    )
    assert baseline.predict(_sample("zero-query", blank)) == 2


def test_tc_u_13_zero_vector_to_ones_distance_is_two():
    """D11 TC-U-13: 영벡터와 [1, 1]의 규약상 거리는 2.0이다."""
    assert euclidean_distance(np.zeros(2), np.ones(2)) == 2.0


@pytest.mark.parametrize(
    "baseline_cls",
    [
        pytest.param(PixelKNNBaseline, id="B0-pixel"),
        pytest.param(HOGKNNBaseline, id="B1-hog"),
    ],
)
def test_tc_u_13_tie_within_tolerance_selects_smaller_class(baseline_cls):
    """D11 TC-U-13: 거리 차가 1e-12 이하인 다른 클래스 동점은 작은 클래스를 고른다."""
    blank = np.zeros((28, 28), dtype=np.float32)
    baseline = baseline_cls().fit(
        [(_sample("tie-class-9", blank), 9), (_sample("tie-class-3", blank), 3)]
    )
    assert baseline.predict(_sample("tie-query", blank)) == 3


@pytest.mark.parametrize("non_finite", [np.nan, np.inf], ids=["NaN", "Inf"])
def test_tc_u_13_non_finite_distance_inputs_raise_value_error(non_finite):
    """D11 TC-U-13: NaN/Inf가 포함된 거리 입력은 ValueError다."""
    invalid = np.array([0.0, non_finite])
    with pytest.raises(ValueError):
        euclidean_distance(invalid, np.zeros(2))


def test_tc_u_13_baseline_feature_dimensions():
    """D11 TC-U-13: 28×28 입력의 B0/B1 특징 차원은 각각 784/1296이다."""
    blank = _sample("feature-dimensions", np.zeros((28, 28), dtype=np.float32))
    assert PixelKNNBaseline._features(blank).shape == (784,)
    assert HOGKNNBaseline._features(blank).shape == (1296,)


@pytest.mark.parametrize(
    "baseline_cls",
    [
        pytest.param(PixelKNNBaseline, id="B0-pixel"),
        pytest.param(HOGKNNBaseline, id="B1-hog"),
    ],
)
def test_tc_u_13_fit_and_predict_support_validation(baseline_cls):
    """D11 TC-U-13 보강: 중복/빈 support와 fit 전 predict는 ValueError다."""
    blank = _sample("validation-sample", np.zeros((28, 28), dtype=np.float32))
    with pytest.raises(ValueError):
        baseline_cls().fit([(blank, 0), (blank, 1)])
    with pytest.raises(ValueError):
        baseline_cls().fit([])
    with pytest.raises(ValueError):
        baseline_cls().predict(blank)
