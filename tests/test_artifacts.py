"""Tests for atomic run artifact writing."""

from __future__ import annotations

import json
import subprocess

import pytest

from foveacore.evaluation.artifacts import (
    ArtifactWriter,
    is_git_dirty,
    validate_stop_reason,
)


def _git(workdir, *args):
    subprocess.run(
        ["git", "-C", str(workdir), *args],
        check=True,
        capture_output=True,
        text=True,
    )


def _git_repo(tmp_path):
    workdir = tmp_path / "repo"
    workdir.mkdir()
    _git(workdir, "init", "-q")
    _git(workdir, "config", "user.email", "test@example.com")
    _git(workdir, "config", "user.name", "Test")
    for directory in ("src", "configs", "locks"):
        (workdir / directory).mkdir()
    (workdir / "src" / "module.py").write_text("value = 1\n", encoding="utf-8")
    _git(workdir, "add", ".")
    _git(workdir, "commit", "-qm", "initial")
    return workdir


def test_manifest_merges_fields_and_detects_clean_dirty_git(tmp_path):
    workdir = _git_repo(tmp_path)
    writer = ArtifactWriter(tmp_path / "artifacts", "run-1", workdir)
    fields = {
        "seeds": {"data": 1, "model": 2, "sampler": 3, "bootstrap": 4, "worker": 5},
        "gpu": "CPU",
        "resources": {"peak_ram_bytes": 123},
    }

    clean_manifest = writer.build_manifest(fields)
    assert clean_manifest["seeds"] == fields["seeds"]
    assert clean_manifest["resources"] == fields["resources"]
    assert clean_manifest["run_status"] == "RUNNING"
    assert clean_manifest["git_dirty"] is False
    assert is_git_dirty(workdir) is False

    (workdir / "src" / "module.py").write_text("value = 2\n", encoding="utf-8")
    dirty_manifest = writer.build_manifest(fields)
    assert dirty_manifest["git_dirty"] is True
    assert is_git_dirty(workdir) is True


def test_atomic_write_preserves_previous_artifact_on_replace_failure(tmp_path, monkeypatch):
    writer = ArtifactWriter(tmp_path / "artifacts", "run-2", tmp_path)
    output = writer.write_artifact("summary.json", {"result": "old"})

    def fail_replace(source, target):
        raise OSError("simulated replace failure")

    monkeypatch.setattr("foveacore.evaluation.artifacts.os.replace", fail_replace)
    with pytest.raises(OSError, match="simulated"):
        writer.write_artifact("summary.json", {"result": "new"})

    assert json.loads(output.read_text(encoding="utf-8")) == {"result": "old"}


def test_record_failure_updates_manifest_atomically(tmp_path):
    writer = ArtifactWriter(tmp_path / "artifacts", "run-3", tmp_path)
    writer.write_manifest({"config": "phase0.yaml", "run_status": "RUNNING"})

    path = writer.record_failure("invalid configuration")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["run_status"] == "FAILED"
    assert manifest["failure_reason"] == "invalid configuration"
    assert manifest["config"] == "phase0.yaml"


@pytest.mark.parametrize(
    "reason",
    ("판정 완료", "관측 소진", "추가 이득 부족", "실험 상한", "N/A"),
)
def test_stop_reason_accepts_contract_values(reason):
    assert validate_stop_reason(reason) == reason


def test_writer_rejects_unknown_stop_reason(tmp_path):
    writer = ArtifactWriter(tmp_path / "artifacts", "run-4", tmp_path)
    with pytest.raises(ValueError, match="stop_reason"):
        writer.write_artifact(
            "traces/inference.jsonl",
            [{"episode": 1, "stop_reason": "unknown"}],
        )
