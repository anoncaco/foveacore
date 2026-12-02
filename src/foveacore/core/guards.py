"""상태 불변성, 개념 가중치, 스트림 접근 경계."""

from __future__ import annotations

import copy
import hashlib
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from foveacore.core.exceptions import FutureDataAccessError, StateMutationError


def _copy_state(value: Any) -> Any:
    """Tensor와 일반 객체를 복원 가능한 형태로 복제한다."""
    try:
        import torch

        if isinstance(value, torch.Tensor):
            return value.detach().clone()
    except ImportError:
        pass
    return copy.deepcopy(value)


def _state_equal(left: Any, right: Any) -> bool:
    """Tensor의 비트 패턴까지 포함해 스냅샷을 비교한다."""
    try:
        import torch

        if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
            if not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor):
                return False
            if left.dtype != right.dtype or tuple(left.shape) != tuple(right.shape):
                return False
            if left.layout != right.layout:
                return False
            if left.layout != torch.strided:
                return bool(torch.equal(left.cpu(), right.cpu()))
            left_bytes = left.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
            right_bytes = right.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
            return left_bytes.numpy().tobytes() == right_bytes.numpy().tobytes()
    except (ImportError, RuntimeError, TypeError):
        pass

    try:
        result = left == right
        if hasattr(result, "all"):
            result = result.all()
            if hasattr(result, "item"):
                result = result.item()
        return bool(result)
    except Exception:
        return False


def _mapping_equal(left: Any, right: Any) -> bool:
    if not hasattr(left, "keys") or not hasattr(right, "keys"):
        return False
    left_keys, right_keys = tuple(left.keys()), tuple(right.keys())
    return left_keys == right_keys and all(
        _state_equal(left[key], right[key]) for key in left_keys
    )


def _model_snapshot(model: Any) -> dict[str, Any]:
    parameters = {
        name: _copy_state(value)
        for name, value in model.named_parameters()
    } if callable(getattr(model, "named_parameters", None)) else {}
    buffers = {
        name: _copy_state(value)
        for name, value in model.named_buffers()
    } if callable(getattr(model, "named_buffers", None)) else {}
    state_dict = model.state_dict() if callable(getattr(model, "state_dict", None)) else {}
    state_dict = _copy_state(state_dict)

    versions = {}
    for name in ("model_version", "version"):
        if hasattr(model, name):
            versions[name] = _copy_state(getattr(model, name))
    return {
        "parameters": parameters,
        "buffers": buffers,
        "state_dict": state_dict,
        "versions": versions,
    }


def _model_changed(model: Any, snapshot: dict[str, Any]) -> bool:
    current = _model_snapshot(model)
    return any(
        not _mapping_equal(current[key], snapshot[key])
        for key in ("parameters", "buffers", "state_dict", "versions")
    )


def _restore_model(model: Any, snapshot: dict[str, Any]) -> None:
    """복원 state_dict와 별도로 비영속 버퍼도 되돌린다."""
    load_state = getattr(model, "load_state_dict", None)
    if callable(load_state):
        load_state(snapshot["state_dict"], strict=False)

    for method_name, key in (
        ("named_parameters", "parameters"),
        ("named_buffers", "buffers"),
    ):
        method = getattr(model, method_name, None)
        if not callable(method):
            continue
        current = dict(method())
        for name, saved in snapshot[key].items():
            target = current.get(name)
            if target is None:
                continue
            if hasattr(target, "copy_") and hasattr(saved, "to"):
                target.copy_(saved.to(device=target.device, dtype=target.dtype))
            else:
                current[name] = _copy_state(saved)

    for name, value in snapshot["versions"].items():
        setattr(model, name, _copy_state(value))


def _restore_memory(path: Path, snapshot: bytes | None) -> None:
    if snapshot is None:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(snapshot)


@dataclass(frozen=True)
class _InferenceSnapshot:
    model: dict[str, Any]
    memory: bytes | None
    memory_digest: bytes | None


class ReadOnlyInferenceGuard:
    """INFER 동안 모델과 memory.json의 상태 변이를 차단·복원한다."""

    @contextmanager
    def infer(self, model: Any, memory_path: str | os.PathLike[str]) -> Iterator[None]:
        eval_method = getattr(model, "eval", None)
        if callable(eval_method):
            eval_method()

        path = Path(memory_path)
        memory = path.read_bytes() if path.exists() else None
        snapshot = _InferenceSnapshot(
            model=_model_snapshot(model),
            memory=memory,
            memory_digest=hashlib.sha256(memory).digest() if memory is not None else None,
        )

        def block_train(*args: Any, **kwargs: Any) -> None:
            raise StateMutationError("INFER 중 model.train() 호출은 허용되지 않습니다.")

        modules_method = getattr(model, "modules", None)
        guarded_modules = (
            list(modules_method())
            if callable(modules_method)
            else [model]
        )
        train_overrides = []
        for module in guarded_modules:
            instance_dict = getattr(module, "__dict__", {})
            had_instance_train = "train" in instance_dict
            original_instance_train = instance_dict.get("train")
            train_overrides.append((module, had_instance_train, original_instance_train))
            module.train = block_train

        def restore() -> None:
            _restore_model(model, snapshot.model)
            _restore_memory(path, snapshot.memory)

        try:
            yield
            current_memory = path.read_bytes() if path.exists() else None
            current_digest = (
                hashlib.sha256(current_memory).digest()
                if current_memory is not None
                else None
            )
            memory_changed = current_digest != snapshot.memory_digest
            model_changed = _model_changed(model, snapshot.model)
            if memory_changed or model_changed:
                raise StateMutationError(
                    "INFER 중 모델 또는 memory.json 상태 변이가 감지되었습니다."
                )
        except BaseException as original_error:
            try:
                restore()
            except BaseException as restore_error:
                if hasattr(original_error, "add_note"):
                    original_error.add_note(
                        f"초기 스냅샷 복원 중 오류: {restore_error!r}"
                    )
            raise
        finally:
            for module, had_instance_train, original_instance_train in reversed(
                train_overrides
            ):
                if had_instance_train:
                    module.train = original_instance_train
                    continue
                try:
                    delattr(module, "train")
                except AttributeError:
                    pass


class PredictionCommitLog:
    """메모리 내 append-only prediction 기록."""

    def __init__(self) -> None:
        self._predictions: list[Any] = []

    def commit(self, prediction: Any) -> None:
        self._predictions.append(_copy_state(prediction))

    @property
    def predictions(self) -> tuple[Any, ...]:
        return tuple(_copy_state(item) for item in self._predictions)

    def __len__(self) -> int:
        return len(self._predictions)

    def __iter__(self):
        return iter(self.predictions)


@dataclass(frozen=True)
class ConceptRegistrationGrant:
    episode_id: str
    concept_id: str


class ConceptWeightGuard:
    """에피소드 후보 개념에 대한 w_c 저장·조회 권한을 통제한다."""

    _INITIAL_MODES = frozenset(
        {"INITIAL", "INITIAL_BUILD", "INITIAL_MEMORY_BUILD", "MEMORY_BUILD", "BUILD"}
    )

    def __init__(self, episode_id: str, C, mode: Any) -> None:
        self.episode_id = episode_id
        self._candidates = frozenset(C)
        self.mode = getattr(mode, "value", mode)
        self._mode_name = str(self.mode).upper()
        self._weights: dict[str, Any] = {}

    def _check_concept(self, concept_id: str) -> None:
        if concept_id not in self._candidates:
            raise ValueError(f"후보 집합 C 밖의 concept_id입니다: {concept_id!r}")

    def write_wc(
        self,
        episode_id: str,
        concept_id: str,
        value: Any,
        grant: ConceptRegistrationGrant | None = None,
    ) -> None:
        self._check_concept(concept_id)

        allowed = False
        if self._mode_name in self._INITIAL_MODES:
            allowed = episode_id == self.episode_id
        elif self._mode_name == "ADAPT":
            allowed = (
                episode_id == self.episode_id
                and isinstance(grant, ConceptRegistrationGrant)
                and grant.episode_id == self.episode_id
                and grant.concept_id == concept_id
            )

        if not allowed:
            raise StateMutationError(
                f"{self._mode_name} 모드에서 w_c 쓰기가 허용되지 않습니다."
            )
        self._weights[concept_id] = _copy_state(value)

    def read_wc(self, concept_id: str) -> Any:
        self._check_concept(concept_id)
        return _copy_state(self._weights[concept_id])


class BoundedStreamCursor:
    """현재 위치 이하만 조회할 수 있는 스트림 커서."""

    def __init__(self, stream, t: int) -> None:
        if isinstance(t, bool) or not isinstance(t, int):
            raise TypeError("t는 정수여야 합니다.")
        self._items = tuple(stream)
        if t < 0 or t >= len(self._items):
            raise ValueError("t는 stream 안의 유효한 현재 인덱스여야 합니다.")
        self.t = t

    def peek(self, index: int) -> Any:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("index는 정수여야 합니다.")
        if index > self.t:
            raise FutureDataAccessError(
                f"현재 인덱스 {self.t} 이후의 스트림 접근은 허용되지 않습니다."
            )
        if index < 0:
            raise IndexError("스트림 인덱스는 음수일 수 없습니다.")
        return self._items[index]

    def __getitem__(self, index: int) -> Any:
        return self.peek(index)
