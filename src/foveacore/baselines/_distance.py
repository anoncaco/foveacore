"""기준선 거리 계산과 경계 규약."""

from __future__ import annotations

import numpy as np

_ZERO_NORM_THRESHOLD = 1e-12


def _as_finite_vector(value, name: str) -> np.ndarray:
    """유한한 1차원 실수 특징 벡터로 변환한다."""
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}는 실수 특징 벡터여야 합니다.") from exc
    if vector.ndim != 1:
        raise ValueError(f"{name}는 1차원 특징 벡터여야 합니다.")
    if not np.isfinite(vector).all():
        raise ValueError(f"{name}에는 NaN 또는 Inf를 사용할 수 없습니다.")
    return vector


def euclidean_distance(left, right) -> float:
    """유클리드 거리를 계산하되 영벡터 경계 규약을 적용한다.

    두 벡터의 norm이 모두 1e-12 미만이면 0.0, 한쪽만 해당하면 2.0이다.
    입력 특징 벡터와 계산된 거리는 유한해야 한다.
    """
    left_vector = _as_finite_vector(left, "left")
    right_vector = _as_finite_vector(right, "right")
    if left_vector.shape != right_vector.shape:
        raise ValueError("거리 계산에는 차원이 같은 특징 벡터가 필요합니다.")

    left_norm = float(np.linalg.norm(left_vector))
    right_norm = float(np.linalg.norm(right_vector))
    if not np.isfinite(left_norm) or not np.isfinite(right_norm):
        raise ValueError("특징 벡터 norm은 유한해야 합니다.")
    left_is_zero = left_norm < _ZERO_NORM_THRESHOLD
    right_is_zero = right_norm < _ZERO_NORM_THRESHOLD
    if left_is_zero and right_is_zero:
        return 0.0
    if left_is_zero or right_is_zero:
        return 2.0

    distance = float(np.linalg.norm(left_vector - right_vector))
    if not np.isfinite(distance):
        raise ValueError("계산된 거리는 유한해야 합니다.")
    return distance


__all__ = ["euclidean_distance"]
