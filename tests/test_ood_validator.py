"""ood_validator.py OOD/전환 disjoint 검증기 테스트 (T3)."""

import pytest

from foveacore.data.ood_validator import DISJOINT_RULES, OODValidator
from foveacore.data.schema import LEGACY_DISJOINT_RULES, OOD_TRANSFER_DISJOINT_RULES
from foveacore.data.validation_metadata import ValidationMetadata, ValidationMetadataStore


def test_disjoint_rules_pass():
    manifests = {
        "p2_non_digit": {"entries": [{"sample_id": f"p2-{i}"} for i in range(3)]},
        "dev_ood": {"entries": [{"sample_id": f"ood-{i}"} for i in range(3)]},
        "test_ood": {"entries": [{"sample_id": f"test-{i}"} for i in range(3)]},
        "phase7_char_transfer": {
            "entries": [{"sample_id": f"p7-{i}"} for i in range(3)]
        },
    }
    v = OODValidator(manifests)
    assert any("저장소가 필요" in error for error in v.validate_disjoint())


def test_disjoint_rules_violation():
    manifests = {
        "p2_non_digit": {"entries": [{"sample_id": "shared-001"}]},
        "dev_ood": {"entries": [{"sample_id": "shared-001"}]},
    }
    v = OODValidator(manifests)
    errors = v.validate_disjoint()
    assert any("저장소가 필요" in error for error in errors)


def test_validate_no_overlap_with_pass():
    manifests = {
        "dev_ood": {"entries": [{"sample_id": f"ood-{i}"} for i in range(3)]},
    }
    v = OODValidator(manifests)
    assert v.validate_no_overlap_with("dev_ood", {"p2-1", "p2-2"}) == []


def test_validate_no_overlap_with_violation():
    manifests = {
        "dev_ood": {"entries": [{"sample_id": "shared-001"}]},
    }
    v = OODValidator(manifests)
    errors = v.validate_no_overlap_with("dev_ood", {"shared-001"})
    assert len(errors) == 1


def test_disjoint_rules_count():
    assert len(LEGACY_DISJOINT_RULES) == 5
    assert DISJOINT_RULES is OOD_TRANSFER_DISJOINT_RULES
    assert len(DISJOINT_RULES) == 8


def test_legacy_validators_do_not_filter_missing_metadata_errors():
    manifests = {"dev_ood": {"entries": [{"sample_id": "ood-missing-metadata"}]}}
    validator = OODValidator(manifests, ValidationMetadataStore())

    for validate in (
        validator.validate_class_writer_source_overlap,
        validator.validate_writer_source_isolation,
    ):
        errors = validate()
        assert any("검증 메타데이터 누락" in error for error in errors)
    assert validator.validate_alphabet_overlap() == []


def _metadata(
    split_name: str,
    sample_id: str,
    *,
    class_id: str = "class-a",
    writer_id: str | None = "writer-a",
    source_id: str = "source-a",
    alphabet_id: str | None = "alphabet-a",
) -> ValidationMetadata:
    return ValidationMetadata(
        split_name=split_name,
        sample_id=sample_id,
        class_id=class_id,
        writer_id=writer_id,
        alphabet_id=alphabet_id,
        source_id=source_id,
    )


@pytest.mark.parametrize("learning_split", ["p2_non_digit", "non_digit_dev"])
@pytest.mark.parametrize("field", ["class_id", "writer_id", "source_id"])
def test_ood_axis_overlap_is_rejected(learning_split: str, field: str):
    shared = "shared-value"
    learning_metadata = {
        "class_id": "class-a",
        "writer_id": "writer-a",
        "source_id": "source-a",
    }
    evaluation_metadata = dict(learning_metadata)
    learning_metadata[field] = shared
    evaluation_metadata[field] = shared
    manifests = {
        learning_split: {
            "entries": [{"sample_id": "learning-1", "sha256": "a" * 64}]
        },
        "test_ood": {
            "entries": [{"sample_id": "evaluation-1", "sha256": "b" * 64}]
        },
    }
    store = ValidationMetadataStore(
        [
            _metadata(learning_split, "learning-1", **learning_metadata),
            _metadata("test_ood", "evaluation-1", **evaluation_metadata),
        ]
    )

    errors = OODValidator(manifests, store).validate_disjoint()

    assert any(f"OOD/전환 {field} DISJOINT 위반" in error for error in errors)


def test_ood_axes_disjoint_pass():
    manifests = {
        "p2_non_digit": {
            "entries": [{"sample_id": "learning-1", "sha256": "a" * 64}]
        },
        "test_ood": {
            "entries": [{"sample_id": "evaluation-1", "sha256": "b" * 64}]
        },
    }
    store = ValidationMetadataStore(
        [
            _metadata("p2_non_digit", "learning-1"),
            _metadata(
                "test_ood",
                "evaluation-1",
                class_id="class-b",
                writer_id="writer-b",
                source_id="source-b",
                alphabet_id="alphabet-b",
            ),
        ]
    )

    assert OODValidator(manifests, store).validate_disjoint() == []


def test_dev_and_test_ood_sample_ids_are_disjoint():
    manifests = {
        "dev_ood": {"entries": [{"sample_id": "shared-ood", "sha256": "a" * 64}]},
        "test_ood": {"entries": [{"sample_id": "shared-ood", "sha256": "b" * 64}]},
    }
    store = ValidationMetadataStore(
        [
            _metadata("dev_ood", "shared-ood"),
            _metadata(
                "test_ood",
                "shared-ood",
                class_id="class-b",
                writer_id="writer-b",
                source_id="source-b",
                alphabet_id="alphabet-b",
            ),
        ]
    )

    errors = OODValidator(manifests, store).validate_disjoint()

    assert any("dev_ood ∩ test_ood" in error for error in errors)


def test_alphabet_overlap_is_warning_only():
    manifests = {
        "p2_non_digit": {
            "entries": [{"sample_id": "learning-1", "sha256": "a" * 64}]
        },
        "test_ood": {
            "entries": [{"sample_id": "evaluation-1", "sha256": "b" * 64}]
        },
    }
    store = ValidationMetadataStore(
        [
            _metadata("p2_non_digit", "learning-1", alphabet_id="latin"),
            _metadata(
                "test_ood",
                "evaluation-1",
                class_id="class-b",
                writer_id="writer-b",
                source_id="source-b",
                alphabet_id="latin",
            ),
        ]
    )
    validator = OODValidator(manifests, store)

    assert validator.validate_disjoint() == []
    warnings = validator.validate_alphabet_overlap()
    assert len(warnings) == 1
    assert "alphabet_id 중복 경고" in warnings[0]


def test_cross_split_image_sha256_duplicate_is_rejected():
    manifests = {
        "p2_non_digit": {
            "entries": [{"sample_id": "learning-1", "sha256": "a" * 64}]
        },
        "test_ood": {
            "entries": [{"sample_id": "evaluation-1", "sha256": "a" * 64}]
        },
    }

    errors = OODValidator(manifests).validate_cross_split_image_duplicates()

    assert len(errors) == 1
    assert "이미지 SHA-256 중복" in errors[0]


def test_cross_split_distinct_image_sha256_pass():
    manifests = {
        "p2_non_digit": {
            "entries": [{"sample_id": "learning-1", "sha256": "a" * 64}]
        },
        "test_ood": {
            "entries": [{"sample_id": "evaluation-1", "sha256": "b" * 64}]
        },
    }

    assert OODValidator(manifests).validate_cross_split_image_duplicates() == []
