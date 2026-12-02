"""Compatibility checks for explicitly forbidden execution policies."""

from dataclasses import dataclass

from .exceptions import (
    OneShotBudgetExceededError,
    PolicyConflictError,
    PretrainingLeakError,
)


@dataclass(frozen=True)
class PolicyDiagnostic:
    code: str
    sample_id: str


@dataclass(frozen=True)
class PolicyValidationReport:
    diagnostics: tuple[PolicyDiagnostic, ...]


class PolicyCompatibilityValidator:
    """Reject documented policy conflicts without imposing an allowlist."""

    @staticmethod
    def validate(
        mode,
        protocol,
        pretraining_policy,
        split_name,
        declared_concept_count,
        support_concept_count,
        digit_template_used,
        numeric_similarity_sample_ids=(),
    ) -> PolicyValidationReport:
        if protocol == "STRICT_1SHOT" and pretraining_policy == "P3":
            raise PolicyConflictError

        if pretraining_policy == "P1" and digit_template_used:
            raise PretrainingLeakError

        if support_concept_count > declared_concept_count:
            raise OneShotBudgetExceededError

        diagnostics = ()
        if pretraining_policy == "P1":
            diagnostics = tuple(
                PolicyDiagnostic("NUMERIC_SIMILARITY", sample_id)
                for sample_id in numeric_similarity_sample_ids
            )
        return PolicyValidationReport(diagnostics)
