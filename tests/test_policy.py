"""Compatibility checks for explicitly forbidden execution policies."""

import pytest

from foveacore.core.exceptions import (
    OneShotBudgetExceededError,
    PolicyConflictError,
    PretrainingLeakError,
)
from foveacore.core.policy import PolicyCompatibilityValidator


def _validate(
    *,
    mode="ADAPT",
    protocol="CONTINUAL",
    pretraining_policy="P1",
    split_name="support_pool",
    declared_concept_count=10,
    support_concept_count=10,
    digit_template_used=False,
    numeric_similarity_sample_ids=(),
):
    return PolicyCompatibilityValidator.validate(
        mode=mode,
        protocol=protocol,
        pretraining_policy=pretraining_policy,
        split_name=split_name,
        declared_concept_count=declared_concept_count,
        support_concept_count=support_concept_count,
        digit_template_used=digit_template_used,
        numeric_similarity_sample_ids=numeric_similarity_sample_ids,
    )


def test_strict_1shot_with_p3_is_rejected():
    with pytest.raises(PolicyConflictError):
        _validate(protocol="STRICT_1SHOT", pretraining_policy="P3")


def test_p1_with_digit_template_is_rejected():
    with pytest.raises(PretrainingLeakError):
        _validate(pretraining_policy="P1", digit_template_used=True)


def test_support_exceeding_declared_concept_count_is_rejected():
    with pytest.raises(OneShotBudgetExceededError):
        _validate(declared_concept_count=10, support_concept_count=11)


def test_p1_numeric_similarity_finding_is_recorded_as_diagnostic():
    report = _validate(numeric_similarity_sample_ids=("similar-1",))

    assert len(report.diagnostics) == 1
    assert report.diagnostics[0].code == "NUMERIC_SIMILARITY"
    assert report.diagnostics[0].sample_id == "similar-1"


def test_unlisted_adapt_continual_p1_dev_stream_combination_is_allowed():
    report = _validate(
        mode="ADAPT",
        protocol="CONTINUAL",
        pretraining_policy="P1",
        split_name="dev_stream",
    )

    assert report.diagnostics == ()
