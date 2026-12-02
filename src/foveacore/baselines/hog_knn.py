"""HOG 특징 공간 무튜닝 1-최근접 이웃 기준선."""

from __future__ import annotations

from collections.abc import Iterable
from numbers import Integral

import numpy as np
from skimage.feature import hog

from foveacore.baselines._distance import euclidean_distance
from foveacore.core.contracts import BlindSample

_TIE_TOLERANCE = 1e-12


class HOGKNNBaseline:
    """HOG 특징을 사용하는 무튜닝 1-NN 분류기.

    ``fit``에는 ``(BlindSample, class_id)`` 쌍을 전달한다. BlindSample에는
    라벨을 저장하지 않으므로 support 라벨은 fit 경계에서만 받는다.
    예측 입력은 라벨이 없는 BlindSample이며 반환값은 가장 가까운 support의
    정수 클래스다. 거리 차이가 1e-12 이하인 동점은 작은 클래스가 우선한다.
    """

    def __init__(self) -> None:
        self._support: tuple[tuple[str, np.ndarray, int], ...] = ()

    @staticmethod
    def _features(sample: BlindSample) -> np.ndarray:
        if not isinstance(sample, BlindSample):
            raise TypeError("입력은 BlindSample이어야 합니다.")
        if sample.image.shape != (28, 28):
            raise ValueError("HOGKNNBaseline 입력 이미지는 28×28이어야 합니다.")
        features = np.asarray(
            hog(
                sample.image,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm="L2-Hys",
                transform_sqrt=False,
                feature_vector=True,
            ),
            dtype=np.float64,
        )
        if not np.isfinite(features).all():
            raise ValueError("특징 벡터에는 NaN 또는 Inf를 사용할 수 없습니다.")
        return features

    def fit(self, support: Iterable[tuple[BlindSample, int]]) -> HOGKNNBaseline:
        """support 샘플과 호출자가 제공한 라벨로 기준선을 적합한다.

        support 안의 sample_id 중복은 ValueError이며, 빈 support도 거부한다.
        """
        fitted: list[tuple[str, np.ndarray, int]] = []
        seen_ids: set[str] = set()
        for item in support:
            if not isinstance(item, tuple) or len(item) != 2:
                raise ValueError("support 항목은 (BlindSample, class_id) 쌍이어야 합니다.")
            sample, label = item
            features = self._features(sample)
            if sample.sample_id in seen_ids:
                raise ValueError(f"지원집합 sample_id가 중복되었습니다: {sample.sample_id!r}")
            if isinstance(label, bool) or not isinstance(label, Integral):
                raise ValueError("class_id는 정수여야 합니다.")
            seen_ids.add(sample.sample_id)
            fitted.append((sample.sample_id, features, int(label)))

        if not fitted:
            raise ValueError("지원집합은 비어 있을 수 없습니다.")
        self._support = tuple(fitted)
        return self

    def predict(self, sample: BlindSample) -> int:
        """BlindSample을 HOG 특징 공간에서 분류해 클래스 정수를 반환한다."""
        if not self._support:
            raise ValueError("predict 전에 비어 있지 않은 지원집합으로 fit해야 합니다.")
        query = self._features(sample)
        distances = [
            (euclidean_distance(query, features), label)
            for _, features, label in self._support
        ]
        minimum_distance = min(distance for distance, _ in distances)
        tied_labels = [
            label
            for distance, label in distances
            if distance - minimum_distance <= _TIE_TOLERANCE
        ]
        return min(tied_labels)


__all__ = ["HOGKNNBaseline"]
