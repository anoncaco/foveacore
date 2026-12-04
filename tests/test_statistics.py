"""TC-U-15 (REQ-P0-10) — Holm 보정 가설 통계 판정."""

import math

import pytest

from foveacore.evaluation.statistics import (
    Decision,
    HypothesisEvaluator,
    HypothesisInput,
    InvalidStatisticsInputError,
    TechnicalStatus,
)


@pytest.mark.parametrize(
    ("lower", "upper", "estimate", "expected"),
    [
        (0.03, 0.05, 0.04, Decision.SUPPORTED),
        (0.05, 0.07, 0.06, Decision.NOT_SUPPORTED),
        (0.04, 0.06, 0.05, Decision.INCONCLUSIVE),
    ],
)
def test_h13_v_upper_bound_cases(lower, upper, estimate, expected):
    report = HypothesisEvaluator().evaluate(
        [
            HypothesisInput(
                hypothesis_id="H13-V",
                estimate=estimate,
                ci_lower=lower,
                ci_upper=upper,
                n=30,
                variance=0.0001,
            )
        ]
    )

    assert report.results[0].decision is expected
    assert report.technical_status is TechnicalStatus.PASS


def test_technical_failure_defers_without_changing_technical_status():
    report = HypothesisEvaluator().evaluate(
        [
            HypothesisInput("H1", 0.2, 0.1, 0.3, 30, 0.0025, mde=0.1),
        ],
        technical_status="TECHNICAL_FAIL",
    )

    assert report.technical_status is TechnicalStatus.TECHNICAL_FAIL
    assert report.results[0].decision is Decision.DEFERRED


def test_reference_p3_hypothesis_and_protocol_are_excluded():
    report = HypothesisEvaluator().evaluate(
        [
            HypothesisInput("H1", 0.2, 0.1, 0.3, 30, 0.0025, mde=0.1),
            HypothesisInput("REFERENCE_P3", math.nan, 0.0, 1.0, -1, -1.0),
            HypothesisInput(
                "P3-condition", math.nan, 0.0, 1.0, -1, -1.0,
                protocol="REFERENCE_P3",
            ),
        ]
    )

    assert [result.hypothesis_id for result in report.results] == ["H1"]
    assert report.excluded_hypotheses == ("REFERENCE_P3", "P3-condition")


@pytest.mark.parametrize(
    ("n", "variance"),
    [(1, 0.01), (30, 0.0)],
)
def test_insufficient_n_or_zero_sigma_is_inconclusive(n, variance):
    result = HypothesisEvaluator().evaluate(
        [HypothesisInput("H1", 0.2, 0.1, 0.3, n, variance, mde=0.1)]
    ).results[0]

    assert result.decision is Decision.INCONCLUSIVE


@pytest.mark.parametrize(
    "values",
    [
        {"estimate": math.nan},
        {"variance": -0.01},
        {"ci_lower": 0.4},
        {"n": -1},
    ],
)
def test_invalid_statistics_input_raises(values):
    arguments = {
        "hypothesis_id": "H1",
        "estimate": 0.2,
        "ci_lower": 0.1,
        "ci_upper": 0.3,
        "n": 30,
        "variance": 0.0025,
    }
    arguments.update(values)

    with pytest.raises(InvalidStatisticsInputError):
        HypothesisEvaluator().evaluate([HypothesisInput(**arguments)])


def test_general_hypothesis_uses_mde_and_companion_constraints():
    evaluator = HypothesisEvaluator()
    supported = evaluator.evaluate(
        [HypothesisInput("H1", 0.12, 0.05, 0.19, 30, 0.0025, mde=0.1)]
    )
    constraint_failure = evaluator.evaluate(
        [
            HypothesisInput(
                "H2",
                0.12,
                0.05,
                0.19,
                30,
                0.0025,
                mde=0.1,
                constraints_satisfied=False,
            )
        ]
    )

    assert supported.results[0].decision is Decision.SUPPORTED
    assert constraint_failure.results[0].decision is Decision.NOT_SUPPORTED


def test_holm_adjustment_widens_strongest_ranked_interval_more():
    hypotheses = [
        HypothesisInput("H-strong", 0.2, 0.1, 0.3, 30, 0.0025),
        HypothesisInput("H-weak", 0.02, -0.08, 0.12, 30, 0.0025),
    ]
    report = HypothesisEvaluator().evaluate(hypotheses)
    intervals = {result.hypothesis_id: result for result in report.results}

    strong = intervals["H-strong"]
    weak = intervals["H-weak"]
    assert strong.ci_upper - strong.estimate > weak.ci_upper - weak.estimate
    assert strong.ci_lower < 0.1
    assert weak.ci_lower == pytest.approx(-0.08)


def test_mece_decisions_include_inconclusive_for_boundary_overlap():
    result = HypothesisEvaluator().evaluate(
        [HypothesisInput("H1", 0.1, -0.01, 0.2, 30, 0.0025, mde=0.1)]
    ).results[0]

    assert result.decision is Decision.INCONCLUSIVE
