"""FoveaCore CLI 진입점 (T1/T3): validate, build-splits, smoke-baseline."""

import argparse
import json
import random
import tempfile
from pathlib import Path

import numpy as np
import yaml

from foveacore.baselines.hog_knn import HOGKNNBaseline
from foveacore.baselines.pixel_knn import PixelKNNBaseline
from foveacore.config import load_phase0_config, validate_phase0_config
from foveacore.core.contracts import BlindSample, make_image_provenance
from foveacore.core.guards import ReadOnlyInferenceGuard
from foveacore.data.mnist import (
    MNIST_FILES,
    download_mnist,
    mnist_available,
    load_mnist,
    sha256_file,
    sha256_image,
    verify_mnist_checksums,
)
from foveacore.data.ood_validator import OODValidator
from foveacore.data.sampler import EpisodeSampler
from foveacore.data.schema import SYNTHETIC_SPLIT_NAMES
from foveacore.data.seal_guard import SEALED_SPLITS, validate_sealed_policy
from foveacore.data.splits import (
    SPLIT_NAMES,
    build_all_mnist_splits,
    load_split_manifest,
    register_manifest,
    validate_combined_split_manifest,
    validate_split_ids_disjoint,
    validate_split_manifest,
    validate_synthetic_splits,
)
from foveacore.data.validation_metadata import (
    ValidationMetadataError,
    ValidationMetadataStore,
)
from foveacore.forbidden_packages import assert_no_forbidden_packages
from foveacore.utils.seed import DEFAULT_SEEDS, initialize_gpu_runtime


def _mnist_train_index(entry: dict, size: int) -> int:
    sample_id = entry.get("sample_id")
    prefix, separator, index_text = sample_id.rpartition("-") if isinstance(sample_id, str) else ("", "", "")
    if prefix != "mn-train" or not separator or not index_text.isdigit():
        raise ValueError(f"MNIST train sample_id가 아닙니다: {sample_id!r}")
    index = int(index_text)
    if index >= size:
        raise ValueError(f"MNIST sample_id 인덱스 범위 초과: {sample_id!r}")
    return index


def _run_smoke_baseline(data_dir: Path, episodes: int) -> None:
    if episodes < 1:
        raise ValueError("--episodes는 1 이상의 정수여야 합니다.")

    raw_dir = data_dir / "raw"
    train_images, train_labels, _, _ = load_mnist(raw_dir)
    support_manifest = load_split_manifest(data_dir / "split_support_pool.json")
    query_manifest = load_split_manifest(data_dir / "split_dev_stream.json")
    support_entries = support_manifest.get("entries", [])
    query_entries = query_manifest.get("entries", [])

    support_candidates: dict[int, list[dict]] = {class_id: [] for class_id in range(10)}
    for entry in support_entries:
        index = _mnist_train_index(entry, len(train_images))
        support_candidates[int(train_labels[index])].append(entry)
    if any(len(entries) < 1 for entries in support_candidates.values()):
        raise ValueError("support_pool에 클래스 0~9 샘플이 최소 1개씩 필요합니다.")

    query_by_class: dict[int, list[dict]] = {class_id: [] for class_id in range(10)}
    for entry in query_entries:
        index = _mnist_train_index(entry, len(train_images))
        query_by_class[int(train_labels[index])].append(entry)
    if any(len(entries) < 20 for entries in query_by_class.values()):
        raise ValueError("dev_stream에 클래스별 query 샘플 20개 이상이 필요합니다.")

    blind_samples: dict[str, BlindSample] = {}

    def to_blind_sample(entry: dict) -> BlindSample:
        sample_id = entry["sample_id"]
        if sample_id not in blind_samples:
            image = train_images[_mnist_train_index(entry, len(train_images))]
            blind_samples[sample_id] = BlindSample(
                sample_id=sample_id,
                image=image,
                stroke_clue_available=False,
                provenance=make_image_provenance(
                    original_hw=image.shape,
                    processed_hw=image.shape,
                    preprocess_profile_id="mnist-raw-v1",
                    image_sha256=sha256_image(image),
                ),
            )
        return blind_samples[sample_id]

    totals = {
        "B0": {"correct": 0, "predictions": 0, "nan": 0},
        "B1": {"correct": 0, "predictions": 0, "nan": 0},
    }
    baselines = (
        ("B0", PixelKNNBaseline),
        ("B1", HOGKNNBaseline),
    )
    with tempfile.TemporaryDirectory(prefix="foveacore-smoke-") as temp_dir:
        memory_path = Path(temp_dir) / "memory.json"
        for episode_index in range(episodes):
            seed = DEFAULT_SEEDS["episode_seed"] + episode_index
            query_rng = random.Random(seed)
            episode_queries = [
                entry
                for class_id in range(10)
                for entry in query_rng.sample(query_by_class[class_id], 20)
            ]
            # EpisodeSampler 계약(후보 총합 < 10,000, D1.md REQ-P0-07)에 따라
            # 에피소드마다 클래스당 유한 후보 집합을 선정해 전달한다.
            candidate_rng = random.Random(seed)
            episode_candidates = {
                class_id: candidate_rng.sample(
                    support_candidates[class_id],
                    min(len(support_candidates[class_id]), 8),
                )
                for class_id in range(10)
            }
            episode = EpisodeSampler(seed=seed).sample(
                tuple(range(10)),
                episode_candidates,
                episode_queries,
            )
            support = [
                (to_blind_sample(entry), class_id)
                for class_id, entry in episode.support.items()
            ]
            for name, baseline_type in baselines:
                baseline = baseline_type().fit(support)
                for entry in episode.query:
                    sample = to_blind_sample(entry)
                    with ReadOnlyInferenceGuard().infer(
                        baseline, memory_path=memory_path
                    ):
                        prediction = baseline.predict(sample)
                    actual = int(
                        train_labels[
                            _mnist_train_index(entry, len(train_images))
                        ]
                    )
                    totals[name]["predictions"] += 1
                    try:
                        finite = bool(np.isfinite(prediction))
                    except TypeError:
                        finite = False
                    if not finite:
                        totals[name]["nan"] += 1
                    elif int(prediction) == actual:
                        totals[name]["correct"] += 1

    for name in ("B0", "B1"):
        result = totals[name]
        accuracy = result["correct"] / result["predictions"]
        print(
            f"{name}: accuracy={accuracy:.6f} "
            f"predictions={result['predictions']} NaN={result['nan']} "
            "stop_reason=N/A"
        )


def _validate_data_integrity(out_dir: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    raw_dir = out_dir / "raw"
    # MNIST 체크섬 (T3-01/02)
    if raw_dir.exists():
        errors.extend(verify_mnist_checksums(raw_dir))

    # 필수 산출물 존재
    required_splits = SPLIT_NAMES
    manifests: dict[str, dict] = {}
    for split_name in required_splits:
        p = out_dir / f"split_{split_name}.json"
        if not p.exists():
            errors.append(f"분할 매니페스트 누락: {p}")
            continue
        try:
            manifests[split_name] = load_split_manifest(p)
            errors.extend(validate_split_manifest(manifests[split_name]))
        except Exception as exc:
            errors.append(f"분할 매니페스트 파싱 실패({split_name}): {exc}")

    vault_path = out_dir / "ground_truth_vault.json"
    if not vault_path.exists():
        errors.append(f"정답 저장소 누락: {vault_path}")

    errors.extend(register_manifest(manifests))
    combined_path = out_dir / "split_manifest_v1.json"
    if combined_path.exists():
        try:
            combined = json.loads(combined_path.read_text(encoding="utf-8"))
            errors.extend(validate_combined_split_manifest(combined))
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
            errors.append(f"결합 분할 매니페스트 파싱 실패({combined_path}): {exc}")
    errors.extend(validate_sealed_policy(manifests))
    errors.extend(validate_split_ids_disjoint(manifests))
    metadata_path = out_dir / "validation_metadata.json"
    metadata_store = None
    if metadata_path.exists():
        try:
            metadata_store = ValidationMetadataStore.load(metadata_path)
        except ValidationMetadataError as exc:
            errors.append(str(exc))
    else:
        populated_splits = any(manifest.get("entries") for manifest in manifests.values())
        if not populated_splits:
            metadata_store = ValidationMetadataStore()
        else:
            errors.append(f"검증 메타데이터 누락: {metadata_path}")
    v = OODValidator(manifests, metadata_store)
    errors.extend(v.validate_disjoint())
    errors.extend(v.validate_cross_split_image_duplicates())
    warnings.extend(v.validate_alphabet_overlap())

    if metadata_store is not None:
        synthetic_manifests: dict[str, dict] = {}
        synthetic_samples: dict[str, list[dict]] = {}
        has_synthetic_records = False
        for split_name in sorted(SYNTHETIC_SPLIT_NAMES):
            records = metadata_store.values_for_split(split_name)
            if records:
                has_synthetic_records = True
            synthetic_manifests[split_name] = {
                "entries": [
                    {"sample_id": record.sample_id} for record in records
                ]
            }
            synthetic_samples[split_name] = [
                {
                    "sample_id": record.sample_id,
                    "structure_id": record.structure_id,
                    "style_id": record.style_id,
                }
                for record in records
            ]
        if has_synthetic_records:
            synthetic_validator = OODValidator(
                synthetic_manifests, metadata_store
            )
            errors.extend(synthetic_validator.validate_synthetic_structure_groups())
            errors.extend(validate_synthetic_splits(synthetic_samples))

    return errors, warnings


def main(argv=None) -> int:
    try:
        initialize_gpu_runtime()
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return 1

    parser = argparse.ArgumentParser(prog="foveacore")
    sub = parser.add_subparsers(dest="command", required=True)

    p_validate = sub.add_parser("validate")
    p_validate.add_argument("--config", default="configs/phase0.yaml")
    p_validate.add_argument("--data-dir", default=None)

    p_splits = sub.add_parser("build-splits")
    p_splits.add_argument("--config", default="configs/phase0.yaml")
    p_splits.add_argument("--out", default="data")

    p_smoke = sub.add_parser("smoke-baseline")
    p_smoke.add_argument("--episodes", type=int, default=3)
    p_smoke.add_argument("--data-dir", default=None)

    args = parser.parse_args(argv)

    try:
        assert_no_forbidden_packages()
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return 1

    if args.command == "validate":
        try:
            cfg = load_phase0_config(args.config)
        except yaml.YAMLError as exc:
            print(f"ERROR: {args.config}: {exc}")
            return 1
        errors = validate_phase0_config(cfg)
        if errors:
            for err in errors:
                print(f"ERROR: {err}")
            return 1
        if args.data_dir is not None:
            data_errors, data_warnings = _validate_data_integrity(Path(args.data_dir))
            for warning in data_warnings:
                print(f"WARNING: {warning}")
            if data_errors:
                for err in data_errors:
                    print(f"ERROR: {err}")
                return 1
        print(f"validate PASS: {args.config}")
        return 0

    if args.command == "build-splits":
        cfg_path = Path(args.config)
        if cfg_path.exists():
            try:
                cfg = load_phase0_config(cfg_path)
            except yaml.YAMLError as exc:
                print(f"ERROR: {cfg_path}: {exc}")
                return 1
            errors = validate_phase0_config(cfg)
            if errors:
                for err in errors:
                    print(f"ERROR: {err}")
                return 1

        out_dir = Path(args.out)
        raw_dir = out_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)

        # 체크섬 사전 검증 (T3-02)
        pre_errors = verify_mnist_checksums(raw_dir)
        if pre_errors and any("체크섬 불일치" in e for e in pre_errors):
            for err in pre_errors:
                print(f"ERROR: {err}")
            return 1

        try:
            checksums = download_mnist(raw_dir)
            print(f"build-splits: MNIST 원본 다운로드 완료 ({len(checksums)}개 파일)")
        except RuntimeError as exc:
            msg = str(exc)
            if "체크섬 불일치" in msg:
                print(f"ERROR: {msg}")
                return 1
            # 파일이 없고 네트워크 실패인 경우
            if not mnist_available(raw_dir):
                print(f"build-splits: MNIST 다운로드 실패({exc})")
                return 1
            print(f"build-splits: MNIST 다운로드 스킵({exc})")

        try:
            manifests = build_all_mnist_splits(
                raw_dir, out_dir, split_seed=DEFAULT_SEEDS["split_seed"]
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"ERROR: {exc}")
            return 1

        disjoint_errors = validate_split_ids_disjoint(manifests)
        if disjoint_errors:
            for err in disjoint_errors:
                print(f"ERROR: {err}")
            return 1
        print(f"build-splits: {out_dir}/split_manifest_v1.json 생성(T3) 완료")
        return 0

    if args.command == "smoke-baseline":
        if args.data_dir is None:
            print("ERROR: smoke-baseline requires --data-dir")
            return 1
        try:
            _run_smoke_baseline(Path(args.data_dir), args.episodes)
        except Exception as exc:
            print(f"ERROR: {exc}")
            return 1
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
