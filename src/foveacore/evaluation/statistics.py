"""Paired-bootstrap 가설 판정 및 Holm 보정."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from numbers import Real
from statistics import NormalDist
from typing import Iterable


class InvalidStatisticsInputError(ValueError):
    """가설 통계 입력이 형식 또는 수치 계약을 위반한 경우."""


class Decision(str, Enum):
    """MECE 가설 판정 결과."""

    SUPPORTED = "SUPPORTED"
    NOT_SUPPORTED = "NOT SUPPORTED"
    INCONCLUSIVE = "INCONCLUSIVE"
    DEFERRED = "DEFERRED"


class TechnicalStatus(str, Enum):
    """가설 판정과 분리된 기술 검증 결과."""

    PASS = "PASS"
    TECHNICAL_FAIL = "TECHNICAL_FAIL"


@dataclass(frozen=True)
class HypothesisInput:
    """한 가설의 paired-bootstrap 요약 입력.

    ``ci_lower``/``ci_upper``는 Holm 보정 전 95% CI이고, ``variance``는
    점추정치의 bootstrap 분산(σ²)이다. CI 보정은 입력 CI의 양쪽 폭을 Holm
    순위별 정규 임계값 비율로 확장한다.
    """

    hypothesis_id: str
    estimate: float
    ci_lower: float
    ci_upper: float
    n: int
    variance: float
    mde: float = 0.0
    constraints_satisfied: bool = True
    protocol: str | None = None


@dataclass(frozen=True)
class HypothesisResult:
    """Holm 보정 CI와 MECE 판정을 포함한 가설 결과."""

    hypothesis_id: str
    decision: Decision
    estimate: float
    ci_lower: float
    ci_upper: float
    n: int


@dataclass(frozen=True)
class EvaluationReport:
    """기술 검증 결과, 가설 결과 및 제외된 P3 가설."""

    technical_status: TechnicalStatus
    results: tuple[HypothesisResult, ...]
    excluded_hypotheses: tuple[str, ...]


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise InvalidStatisticsInputError(f"{name}는 실수여야 합니다.")
    converted = float(value)
    if not math.isfinite(converted):
        raise InvalidStatisticsInputError(f"{name}는 유한해야 합니다.")
    return converted


def _validate_hypothesis(item: HypothesisInput) -> None:
    if not isinstance(item, HypothesisInput):
        raise InvalidStatisticsInputError(
            "hypotheses 원소는 HypothesisInput이어야 합니다."
        )
    if not isinstance(item.hypothesis_id, str) or not item.hypothesis_id.strip():
        raise InvalidStatisticsInputError(
            "hypothesis_id는 비어 있지 않은 문자열이어야 합니다."
        )
    if isinstance(item.n, bool) or not isinstance(item.n, int) or item.n < 0:
        raise InvalidStatisticsInputError("n은 0 이상의 정수여야 합니다.")
    estimate = _finite_number(item.estimate, "estimate")
    ci_lower = _finite_number(item.ci_lower, "ci_lower")
    ci_upper = _finite_number(item.ci_upper, "ci_upper")
    variance = _finite_number(item.variance, "variance")
    mde = _finite_number(item.mde, "mde")
    if variance < 0:
        raise InvalidStatisticsInputError("variance는 음수일 수 없습니다.")
    if mde < 0:
        raise InvalidStatisticsInputError("mde는 음수일 수 없습니다.")
    if ci_lower > ci_upper or not ci_lower <= estimate <= ci_upper:
        raise InvalidStatisticsInputError(
            "CI는 ci_lower <= estimate <= ci_upper를 만족해야 합니다."
        )
    if not isinstance(item.constraints_satisfied, bool):
        raise InvalidStatisticsInputError(
            "constraints_satisfied는 bool이어야 합니다."
        )
    if item.protocol is not None and (
        not isinstance(item.protocol, str) or not item.protocol.strip()
    ):
        raise InvalidStatisticsInputError(
            "protocol은 비어 있지 않은 문자열이어야 합니다."
        )


class HypothesisEvaluator:
    """Holm 보정 paired-bootstrap CI를 이용해 가설을 판정한다.

    Holm 순위별 유의수준 ``alpha / (m - rank)``로 CI를 확장한다.
    원 입력이 요약 통계이므로 p값 순위는 정규 근사(분산 기반), CI 확장도 입력
    95% CI의 폭에 대한 정규 임계값 비율로 계산한다.
    """

    def __init__(self, alpha: float = 0.05, f_max: float = 0.05) -> None:
        self.alpha = _finite_number(alpha, "alpha")
        self.f_max = _finite_number(f_max, "f_max")
        if not 0 < self.alpha < 1:
            raise InvalidStatisticsInputError("alpha는 0과 1 사이여야 합니다.")
        if self.f_max < 0:
            raise InvalidStatisticsInputError("f_max는 음수일 수 없습니다.")

    def evaluate(
        self,
        hypotheses: Iterable[HypothesisInput],
        technical_status: TechnicalStatus | str = TechnicalStatus.PASS,
    ) -> EvaluationReport:
        """가설군을 Holm 보정하고 기술 상태와 분리해 판정한다.

        ``hypothesis_id == "REFERENCE_P3"`` 또는 ``protocol ==
        "REFERENCE_P3"``인 입력은 검증·보정·판정 대상에서 제외한다.
        """
        try:
            status = TechnicalStatus(technical_status)
        except (TypeError, ValueError) as exc:
            raise InvalidStatisticsInputError(
                f"지원하지 않는 technical_status입니다: {technical_status!r}"
            ) from exc

        try:
            inputs = tuple(hypotheses)
        except TypeError as exc:
            raise InvalidStatisticsInputError(
                "hypotheses는 반복 가능해야 합니다."
            ) from exc

        included: list[HypothesisInput] = []
        excluded: list[str] = []
        seen_ids: set[str] = set()
        for item in inputs:
            if not isinstance(item, HypothesisInput):
                raise InvalidStatisticsInputError(
                    "hypotheses 원소는 HypothesisInput이어야 합니다."
                )
            if (
                item.hypothesis_id == "REFERENCE_P3"
                or item.protocol == "REFERENCE_P3"
            ):
                excluded.append(item.hypothesis_id)
                continue
            _validate_hypothesis(item)
            if item.hypothesis_id in seen_ids:
                raise InvalidStatisticsInputError(
                    f"중복 hypothesis_id입니다: {item.hypothesis_id}"
                )
            seen_ids.add(item.hypothesis_id)
            included.append(item)

        adjusted = self._holm_intervals(included)
        results = tuple(
            HypothesisResult(
                hypothesis_id=item.hypothesis_id,
                decision=self._decide(item, bounds, status),
                estimate=float(item.estimate),
                ci_lower=bounds[0],
                ci_upper=bounds[1],
                n=item.n,
            )
            for item, bounds in zip(included, adjusted)
        )
        return EvaluationReport(
            technical_status=status,
            results=results,
            excluded_hypotheses=tuple(excluded),
        )

    def _holm_intervals(
        self, hypotheses: list[HypothesisInput]
    ) -> list[tuple[float, float]]:
        count = len(hypotheses)
        if count == 0:
            return []

        normal = NormalDist()
        ranked: list[tuple[float, str, int]] = []
        for index, item in enumerate(hypotheses):
            sigma = math.sqrt(float(item.variance))
            if item.n < 2 or sigma == 0:
                p_value = 1.0
            else:
                null_value = self.f_max if item.hypothesis_id == "H13-V" else 0.0
                z_score = (float(item.estimate) - null_value) / sigma
                p_value = math.erfc(abs(z_score) / math.sqrt(2.0))
            ranked.append((p_value, item.hypothesis_id, index))

        ranked.sort()
        intervals: list[tuple[float, float] | None] = [None] * count
        z_95 = normal.inv_cdf(1.0 - 0.05 / 2.0)
        for rank, (_, _, index) in enumerate(ranked):
            item = hypotheses[index]
            alpha_at_rank = self.alpha / (count - rank)
            critical_value = normal.inv_cdf(1.0 - alpha_at_rank / 2.0)
            scale = critical_value / z_95
            estimate = float(item.estimate)
            intervals[index] = (
                estimate + (float(item.ci_lower) - estimate) * scale,
                estimate + (float(item.ci_upper) - estimate) * scale,
            )
        return [bounds for bounds in intervals if bounds is not None]

    def _decide(
        self,
        item: HypothesisInput,
        interval: tuple[float, float],
        technical_status: TechnicalStatus,
    ) -> Decision:
        if technical_status is TechnicalStatus.TECHNICAL_FAIL:
            return Decision.DEFERRED
        if item.n < 2 or float(item.variance) == 0:
            return Decision.INCONCLUSIVE

        estimate = float(item.estimate)
        lower, upper = interval
        if item.hypothesis_id == "H13-V":
            if estimate > self.f_max or lower > self.f_max:
                return Decision.NOT_SUPPORTED
            if upper <= self.f_max and estimate <= self.f_max:
                return Decision.SUPPORTED
            return Decision.INCONCLUSIVE

        if (
            estimate <= 0
            or upper < float(item.mde)
            or not item.constraints_satisfied
        ):
            return Decision.NOT_SUPPORTED
        if (
            lower > 0
            and estimate >= float(item.mde)
            and item.constraints_satisfied
        ):
            return Decision.SUPPORTED
        return Decision.INCONCLUSIVE
