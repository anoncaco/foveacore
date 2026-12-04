"""Atomic writing of run artifacts and provenance manifests."""

from __future__ import annotations

import csv
import io
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePath
from typing import Any

STOP_REASONS = frozenset(
    {"판정 완료", "관측 소진", "추가 이득 부족", "실험 상한", "N/A"}
)
_DIRTY_PATHS = (":(top)src", ":(top)configs", ":(top)locks", ":(top,literal)pyproject.toml")


def _git_status(workdir: str | os.PathLike[str]) -> tuple[bool, str | None]:
    """Return whether scoped project paths are dirty, plus any detection error."""
    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(Path(workdir)),
                "status",
                "--porcelain",
                "--untracked-files=all",
                "--",
                *_DIRTY_PATHS,
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return True, f"{type(exc).__name__}: {exc}"
    if result.returncode != 0:
        detail = result.stderr.strip() or f"git status exited with {result.returncode}"
        return True, detail
    return bool(result.stdout.strip()), None


def is_git_dirty(workdir: str | os.PathLike[str]) -> bool:
    """Detect modifications under ``src/``, ``configs/``, ``locks/`` or pyproject.

    Detection failures are treated as dirty so callers cannot mistake an
    unknown repository state for a clean one.
    """
    dirty, _ = _git_status(workdir)
    return dirty


def validate_stop_reason(value: object) -> str:
    """Return a supported stop reason or raise ``ValueError``."""
    if not isinstance(value, str) or value not in STOP_REASONS:
        raise ValueError(
            f"stop_reason은 다음 중 하나여야 합니다: {', '.join(sorted(STOP_REASONS))}"
        )
    return value


def _validate_stop_reasons(value: object) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key == "stop_reason":
                validate_stop_reason(item)
            else:
                _validate_stop_reasons(item)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for item in value:
            _validate_stop_reasons(item)


def _encode_content(path: Path, content: object) -> bytes | None:
    """Encode structured/text content; return None for file-copy inputs."""
    if isinstance(content, (str, bytes, bytearray, os.PathLike)):
        return None
    if isinstance(content, Mapping) or (
        isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray))
    ):
        _validate_stop_reasons(content)
        if path.suffix == ".csv":
            return _encode_csv(content)
        if path.suffix == ".jsonl":
            records = content if isinstance(content, Sequence) else [content]
            return "".join(
                json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
                for record in records
            ).encode("utf-8")
        return json.dumps(
            content, ensure_ascii=False, indent=2, allow_nan=False
        ).encode("utf-8") + b"\n"
    raise TypeError("content는 dict/list, text, bytes 또는 파일 경로여야 합니다.")


def _encode_csv(content: Mapping[str, Any] | Sequence[Any]) -> bytes:
    if isinstance(content, Mapping):
        if "rows" in content and "fieldnames" in content:
            fieldnames = content["fieldnames"]
            rows = content["rows"]
        else:
            rows = [content]
            fieldnames = list(content)
    else:
        rows = content
        fieldnames = list(rows[0]) if rows and isinstance(rows[0], Mapping) else []
    if not isinstance(fieldnames, Sequence) or isinstance(fieldnames, (str, bytes)):
        raise TypeError("CSV fieldnames는 문자열 시퀀스여야 합니다.")
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise TypeError("CSV rows는 매핑 시퀀스여야 합니다.")
    stream = io.StringIO(newline="")
    if fieldnames:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            if not isinstance(row, Mapping):
                raise TypeError("CSV 각 행은 매핑이어야 합니다.")
            writer.writerow(row)
    return stream.getvalue().encode("utf-8")


class ArtifactWriter:
    """Write files below one ``artifacts/<run_id>/`` directory atomically.

    Structured values are JSON (or CSV/JSONL for those suffixes); text and
    bytes are written as-is, and path-like values are copied as binary files.
    This keeps serialization choices with the caller while providing one
    reusable interface for the smoke pipeline and later run commands.
    """

    def __init__(
        self,
        artifact_root: str | os.PathLike[str],
        run_id: str,
        workdir: str | os.PathLike[str] | None = None,
    ) -> None:
        """Create the run directory and configure scoped git-dirty detection."""
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id는 비어 있지 않은 문자열이어야 합니다.")
        if PurePath(run_id).name != run_id or run_id in {".", ".."}:
            raise ValueError("run_id는 단일 디렉터리 이름이어야 합니다.")
        self.artifact_root = Path(artifact_root)
        self.run_id = run_id
        self.run_dir = self.artifact_root / run_id
        self.workdir = Path(workdir) if workdir is not None else Path.cwd()
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def build_manifest(self, fields: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Build a manifest, preserving caller fields and recording git status."""
        if fields is not None and not isinstance(fields, Mapping):
            raise TypeError("manifest fields는 매핑이어야 합니다.")
        manifest: dict[str, Any] = {
            "run_id": self.run_id,
            "run_status": "RUNNING",
            "failure_reason": None,
        }
        if fields:
            manifest.update(fields)
        dirty, error = _git_status(self.workdir)
        manifest["git_dirty"] = dirty
        if error is not None:
            manifest["git_dirty_error"] = error
        else:
            manifest.pop("git_dirty_error", None)
        return manifest

    def write_manifest(self, fields: Mapping[str, Any] | None = None) -> Path:
        """Build and atomically save ``manifest.json``."""
        return self.write_artifact("manifest.json", self.build_manifest(fields))

    def write_artifact(self, relative_path: str | os.PathLike[str], content: object) -> Path:
        """Atomically save structured data, text, bytes, or a source file copy."""
        relative = Path(relative_path)
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError("산출물 경로는 run 디렉터리 내부의 상대 경로여야 합니다.")
        target = self.run_dir / relative
        resolved_root = self.run_dir.resolve()
        if not target.parent.resolve().is_relative_to(resolved_root):
            raise ValueError("산출물 경로가 run 디렉터리 밖을 가리킵니다.")
        target.parent.mkdir(parents=True, exist_ok=True)

        payload = _encode_content(target, content)
        if target.name == "inference.jsonl" or target.suffix in {".json", ".jsonl"}:
            if payload is None and isinstance(content, os.PathLike):
                try:
                    _validate_stop_reasons(json.loads(Path(content).read_text(encoding="utf-8")))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    pass
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=target.parent, prefix=f".{target.name}.", delete=False
            ) as temporary:
                temporary_path = Path(temporary.name)
                if payload is not None:
                    temporary.write(payload)
                elif isinstance(content, (bytes, bytearray)):
                    temporary.write(content)
                elif isinstance(content, str):
                    temporary.write(content.encode("utf-8"))
                else:
                    with Path(content).open("rb") as source:
                        shutil.copyfileobj(source, temporary)
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(temporary_path, target)
            temporary_path = None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        return target

    def record_failure(self, failure_reason: str) -> Path:
        """Atomically mark the run failed without replacing other manifest data."""
        if not isinstance(failure_reason, str) or not failure_reason.strip():
            raise ValueError("failure_reason는 비어 있지 않은 문자열이어야 합니다.")
        manifest_path = self.run_dir / "manifest.json"
        try:
            current = json.loads(manifest_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            current = self.build_manifest()
        if not isinstance(current, dict):
            raise ValueError("기존 manifest.json은 JSON 객체여야 합니다.")
        current["run_status"] = "FAILED"
        current["failure_reason"] = failure_reason
        return self.write_artifact("manifest.json", current)


__all__ = [
    "ArtifactWriter",
    "STOP_REASONS",
    "is_git_dirty",
    "validate_stop_reason",
]
