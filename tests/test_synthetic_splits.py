"""합성 structure_id 그룹 분할·메타데이터·CLI 검증 테스트."""

import json
from pathlib import Path

import pytest

from foveacore.__main__ import _validate_data_integrity, main
from foveacore.data.schema import SPLIT_NAMES
from foveacore.data.splits import (
    SplitManifestError,
    build_split_manifest,
    build_synthetic_splits,
    load_split_manifest,
    validate_synthetic_splits,
)
from foveacore.data.validation_metadata import ValidationMetadataStore


SEALED = {
    "official_test": "SEALED",
    "reserved_sealed": "SEALED",
    "dev_ood": "SEALED",
    "test_ood": "SEALED",
    "phase7_char_transfer": "SEALED",
}


def _samples(structure_count=20, style_count=2):
    return [
        {
            "sample_id": f"synthetic-{structure_index:02d}-{style_index:02d}",
            "structure_id": f"structure-{structure_index:02d}",
            "style_id": f"style-{style_index:02d}",
            "sha256": f"sha-{structure_index:02d}-{style_index:02d}",
            "phash": f"phash-{structure_index:02d}-{style_index:02d}",
            "class_id": f"class-{structure_index:02d}",
            "source_id": "synthetic",
        }
        for structure_index in range(structure_count)
        for style_index in range(style_count)
    ]


def _metadata_records(split_samples):
    return [
        {
            "split_name": split_name,
            "sample_id": sample["sample_id"],
            "class_id": sample["class_id"],
            "writer_id": None,
            "alphabet_id": None,
            "source_id": sample["source_id"],
            "structure_id": sample["structure_id"],
            "style_id": sample["style_id"],
        }
        for split_name, samples in split_samples.items()
        for sample in samples
    ]


def _write_empty_slots(out_dir: Path):
    for split_name in SPLIT_NAMES:
        build_split_manifest(
            [],
            split_name,
            SEALED.get(split_name, "OPEN"),
            out_path=out_dir / f"split_{split_name}.json",
        )
    (out_dir / "ground_truth_vault.json").write_text(
        '{"labels": {}}', encoding="utf-8"
    )


def _config_path():
    return Path(__file__).resolve().parents[1] / "configs" / "phase0.yaml"


def test_build_synthetic_splits_keeps_styles_together_and_uses_group_ratios():
    split_samples = build_synthetic_splits(_samples())

    assert set(split_samples) == {"train", "dev", "test"}
    structure_splits = {}
    for split_name, samples in split_samples.items():
        for sample in samples:
            structure_splits.setdefault(sample["structure_id"], set()).add(
                split_name
            )
        assert len({sample["structure_id"] for sample in samples}) == {
            "train": 14,
            "dev": 3,
            "test": 3,
        }[split_name]
    assert all(len(splits) == 1 for splits in structure_splits.values())
    assert validate_synthetic_splits(split_samples) == []


def test_build_synthetic_splits_is_deterministic_and_input_order_independent():
    samples = _samples()
    first = build_synthetic_splits(samples, split_seed=1001)
    second = build_synthetic_splits(list(reversed(samples)), split_seed=1001)

    assert first == second


def test_validate_synthetic_splits_rejects_cross_split_structure_style():
    split_samples = build_synthetic_splits(_samples())
    moved = dict(split_samples["dev"][0])
    moved["split_name"] = "train"
    split_samples["train"].append(moved)

    errors = validate_synthetic_splits(split_samples)

    assert any("structure_id 교차 split" in error for error in errors)
    assert any("sample_id" in error and "중복" in error for error in errors)


def test_validate_synthetic_splits_rejects_group_ratio_violation():
    split_samples = build_synthetic_splits(_samples())
    moved_structure = split_samples["train"][0]["structure_id"]
    moved = [
        sample
        for sample in split_samples["train"]
        if sample["structure_id"] == moved_structure
    ]
    split_samples["train"] = [
        sample
        for sample in split_samples["train"]
        if sample["structure_id"] != moved_structure
    ]
    split_samples["dev"].extend(moved)

    errors = validate_synthetic_splits(split_samples)

    assert not any("structure_id 교차 split" in error for error in errors)
    assert any("그룹 비율 위반" in error for error in errors)


def test_validation_metadata_roundtrip_preserves_synthetic_fields(tmp_path):
    split_samples = build_synthetic_splits(_samples())
    store = ValidationMetadataStore.from_records(_metadata_records(split_samples))
    path = tmp_path / "validation_metadata.json"

    store.save(path)
    restored = ValidationMetadataStore.load(path)

    assert len(restored) == len(store)
    original = store.get("train", store.values_for_split("train")[0].sample_id)
    record = restored.get("train", original.sample_id)
    assert record == original
    assert record.structure_id is not None
    assert record.style_id is not None


def test_public_manifest_does_not_expose_structure_or_style(tmp_path):
    sample = _samples(1, 1)[0]
    manifest = build_split_manifest([sample], "support_pool")
    assert "structure_id" not in manifest["entries"][0]
    assert "style_id" not in manifest["entries"][0]

    manifest["entries"][0]["structure_id"] = sample["structure_id"]
    path = tmp_path / "split_support_pool.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(SplitManifestError, match="금지 필드"):
        load_split_manifest(path)


def test_validate_data_integrity_accepts_valid_synthetic_metadata(tmp_path):
    _write_empty_slots(tmp_path)
    split_samples = build_synthetic_splits(_samples())
    ValidationMetadataStore.from_records(_metadata_records(split_samples)).save(
        tmp_path / "validation_metadata.json"
    )

    errors, warnings = _validate_data_integrity(tmp_path)

    assert errors == []
    assert warnings == []


def test_validate_cli_rejects_cross_split_synthetic_structure(tmp_path, capsys):
    _write_empty_slots(tmp_path)
    split_samples = build_synthetic_splits(_samples())
    moved = dict(split_samples["dev"][0])
    moved["split_name"] = "train"
    split_samples["train"].append(moved)
    ValidationMetadataStore.from_records(_metadata_records(split_samples)).save(
        tmp_path / "validation_metadata.json"
    )

    assert main(
        ["validate", "--config", str(_config_path()), "--data-dir", str(tmp_path)]
    ) == 1
    output = capsys.readouterr().out
    assert "structure_id 교차 split" in output
    assert "Traceback" not in output
