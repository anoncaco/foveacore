"""모델 파라미터, 저장량, 실행 비용 및 FLOPs 계측."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from fvcore.nn import FlopCountAnalysis

PARAM_COUNT_LIMIT = 1_000_000_000
WEIGHT_BYTES_LIMIT = 4 * 1024**3
MIN_WARMUP_RUNS = 3


@dataclass(frozen=True)
class ParameterReport:
    """모델의 활성·동결 파라미터 및 버퍼 크기 보고서."""

    active: int
    frozen: int
    total: int
    active_bytes: int
    frozen_bytes: int
    total_bytes: int
    buffer_count: int
    buffer_bytes: int
    duplicate_removed: int
    within_param_limit: bool
    within_weight_limit: bool


@dataclass(frozen=True)
class StorageReport:
    """가중치, 기억, 체크포인트 및 격리 저장량 보고서."""

    weights_bytes: int | float | None
    memory_initial_bytes: int | float | None
    memory_bytes_per_experience: int | float | None
    checkpoint_bytes: int | float | None
    quarantine_bytes: int | float | None


@dataclass(frozen=True)
class PeakReport:
    """실행 중 관측한 RAM 및 VRAM 최고 사용량."""

    peak_ram_bytes: int
    peak_vram_bytes: int | None
    warmup_runs: int
    synced: bool
    device: str | None


@dataclass(frozen=True)
class ExperienceCostReport:
    """경험 한 회의 실행 시간, 업데이트 및 FLOPs 보고서."""

    wall_clock_seconds: float
    update_count: int
    flops: int | None


@dataclass(frozen=True)
class FlopsReport:
    """FLOPs 총계와 계측을 지원하지 않은 연산별 호출 횟수."""

    total_flops: int
    unsupported_ops: tuple[tuple[str, int], ...]


def _validate_warmup_runs(warmup_runs: int) -> None:
    if (
        isinstance(warmup_runs, bool)
        or not isinstance(warmup_runs, int)
        or warmup_runs < MIN_WARMUP_RUNS
    ):
        raise ValueError(f"warmup_runs는 {MIN_WARMUP_RUNS} 이상이어야 합니다.")


def _file_size(path: str | os.PathLike[str]) -> int:
    """파일 또는 디렉터리 안의 일반 파일 크기를 합산한다."""
    try:
        target = Path(path)
        if target.is_file():
            return target.stat().st_size
        if target.is_dir():
            size = 0
            for root, dirs, files in os.walk(target, followlinks=False):
                dirs[:] = [
                    name
                    for name in dirs
                    if not (Path(root) / name).is_symlink()
                ]
                for name in files:
                    file_path = Path(root) / name
                    if not file_path.is_symlink() and file_path.is_file():
                        size += file_path.stat().st_size
            return size
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f"저장량 경로를 읽을 수 없습니다: {path!r}") from exc
    raise ValueError(f"저장량 경로가 파일 또는 디렉터리가 아닙니다: {path!r}")


def measure_storage(
    weights_path: str | os.PathLike[str] | None = None,
    memory_path: str | os.PathLike[str] | None = None,
    memory_path_after: str | os.PathLike[str] | None = None,
    experiences: int = 1,
    checkpoint_path: str | os.PathLike[str] | None = None,
    quarantine_path: str | os.PathLike[str] | None = None,
) -> StorageReport:
    """지정된 저장 경로의 크기와 경험당 기억 증가량을 측정한다.

    디렉터리 경로는 내부 일반 파일 크기의 합계로 계산한다. 경로가
    ``None``이면 해당 필드도 ``None``으로 보고한다.
    ``experiences``는 저장 경로와 무관하게 1 이상의 정수여야 한다.
    """
    if (
        isinstance(experiences, bool)
        or not isinstance(experiences, int)
        or experiences < 1
    ):
        raise ValueError("experiences는 1 이상의 정수여야 합니다.")

    if memory_path_after is not None:
        if memory_path is None:
            raise ValueError("경험당 증가량 측정에는 memory_path가 필요합니다.")

    weights_bytes = None if weights_path is None else _file_size(weights_path)
    memory_initial_bytes = None if memory_path is None else _file_size(memory_path)
    memory_bytes_per_experience = None
    if memory_path_after is not None:
        after_bytes = _file_size(memory_path_after)
        memory_bytes_per_experience = (
            after_bytes - memory_initial_bytes
        ) / experiences
    checkpoint_bytes = (
        None if checkpoint_path is None else _file_size(checkpoint_path)
    )
    quarantine_bytes = (
        None if quarantine_path is None else _file_size(quarantine_path)
    )
    return StorageReport(
        weights_bytes=weights_bytes,
        memory_initial_bytes=memory_initial_bytes,
        memory_bytes_per_experience=memory_bytes_per_experience,
        checkpoint_bytes=checkpoint_bytes,
        quarantine_bytes=quarantine_bytes,
    )


def _read_rss_bytes() -> int:
    """Linux /proc/self/status에서 현재 VmRSS를 바이트 단위로 읽는다."""
    try:
        with open("/proc/self/status", encoding="ascii") as status_file:
            for line in status_file:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError) as exc:
        raise ValueError("프로세스 RSS를 읽을 수 없습니다.") from exc
    raise ValueError("/proc/self/status에 VmRSS 항목이 없습니다.")


def _cuda_device(device: str | None) -> tuple[bool, str | None, Any]:
    """CUDA 계측 여부, 장치 이름 및 torch.device를 반환한다."""
    try:
        parsed = torch.device(device) if device is not None else None
    except (RuntimeError, TypeError) as exc:
        raise ValueError(f"유효하지 않은 device입니다: {device!r}") from exc

    if parsed is not None and parsed.type not in ("cpu", "cuda"):
        raise ValueError(f"지원하지 않는 device입니다: {device!r}")
    if parsed is not None and parsed.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA를 사용할 수 없습니다.")
    if parsed is not None and parsed.type == "cpu":
        return False, None, parsed
    if not torch.cuda.is_available():
        return False, None, None

    actual = parsed or torch.device("cuda", torch.cuda.current_device())
    try:
        torch.cuda.get_device_properties(actual)
    except (AssertionError, RuntimeError, ValueError) as exc:
        raise ValueError(f"유효하지 않은 CUDA device입니다: {device!r}") from exc
    return True, str(actual), actual


def measure_peak(
    fn: Callable[..., Any],
    *args: Any,
    warmup_runs: int = MIN_WARMUP_RUNS,
    sync: bool = True,
    device: str | None = None,
) -> PeakReport:
    """워밍업 후 한 번 실행해 RAM 및 CUDA peak memory를 측정한다.

    CUDA 미사용 환경에서는 VRAM을 계측할 수 없으므로
    ``peak_vram_bytes=None`` 및 ``synced=False``를 반환한다.
    """
    if not callable(fn):
        raise ValueError("fn은 호출 가능해야 합니다.")
    _validate_warmup_runs(warmup_runs)
    if not isinstance(sync, bool):
        raise ValueError("sync는 bool이어야 합니다.")
    use_cuda, device_name, cuda_device = _cuda_device(device)

    for _ in range(warmup_runs):
        fn(*args)

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(cuda_device)
        if sync:
            torch.cuda.synchronize(cuda_device)

    entry_rss = _read_rss_bytes()
    peak_rss = [entry_rss]
    stop_sampling = threading.Event()

    def sample_rss() -> None:
        while not stop_sampling.wait(0.01):
            try:
                peak_rss[0] = max(peak_rss[0], _read_rss_bytes())
            except ValueError:
                # 진입 시 RSS는 이미 검증했으므로 일시적 샘플 실패는 건너뛴다.
                continue

    sampler = threading.Thread(target=sample_rss, daemon=True)
    sampler.start()
    try:
        fn(*args)
        if use_cuda and sync:
            torch.cuda.synchronize(cuda_device)
    finally:
        try:
            peak_rss[0] = max(peak_rss[0], _read_rss_bytes())
        finally:
            stop_sampling.set()
            sampler.join()

    peak_vram_bytes = (
        int(torch.cuda.max_memory_allocated(cuda_device)) if use_cuda else None
    )
    return PeakReport(
        peak_ram_bytes=peak_rss[0],
        peak_vram_bytes=peak_vram_bytes,
        warmup_runs=warmup_runs,
        synced=bool(use_cuda and sync),
        device=device_name,
    )


def measure_experience_cost(
    fn: Callable[..., Any],
    *args: Any,
    update_count: int = 1,
    flops: int | None = None,
    warmup_runs: int = MIN_WARMUP_RUNS,
    sync: bool = True,
) -> ExperienceCostReport:
    """워밍업 후 실행 한 회의 wall-clock 비용을 측정한다."""
    if not callable(fn):
        raise ValueError("fn은 호출 가능해야 합니다.")
    _validate_warmup_runs(warmup_runs)
    if (
        isinstance(update_count, bool)
        or not isinstance(update_count, int)
        or update_count < 1
    ):
        raise ValueError("update_count는 1 이상의 정수여야 합니다.")
    if flops is not None and (
        isinstance(flops, bool) or not isinstance(flops, int) or flops < 0
    ):
        raise ValueError("flops는 0 이상의 정수 또는 None이어야 합니다.")
    if not isinstance(sync, bool):
        raise ValueError("sync는 bool이어야 합니다.")

    for _ in range(warmup_runs):
        fn(*args)

    use_cuda = torch.cuda.is_available()
    if use_cuda and sync:
        torch.cuda.synchronize()
    start = time.perf_counter()
    fn(*args)
    if use_cuda and sync:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return ExperienceCostReport(
        wall_clock_seconds=elapsed,
        update_count=update_count,
        flops=flops,
    )


def measure_flops(model: torch.nn.Module, inputs: tuple[Any, ...]) -> FlopsReport:
    """fvcore로 모델의 총 FLOPs와 지원되지 않은 연산 호출 수를 계측한다."""
    if not isinstance(model, torch.nn.Module):
        raise ValueError("model은 torch.nn.Module이어야 합니다.")
    if not isinstance(inputs, tuple) or not inputs:
        raise ValueError("inputs는 비어 있지 않은 tuple이어야 합니다.")
    try:
        analysis = FlopCountAnalysis(model, inputs)
        analysis.unsupported_ops_warnings(False)
        analysis.uncalled_modules_warnings(False)
        total_flops = int(analysis.total())
        unsupported_ops = tuple(
            sorted((str(name), int(count)) for name, count in analysis.unsupported_ops().items())
        )
    except (TypeError, RuntimeError, ValueError) as exc:
        raise ValueError("모델 FLOPs를 계측할 수 없습니다.") from exc
    return FlopsReport(
        total_flops=total_flops,
        unsupported_ops=unsupported_ops,
    )


def _profile_parameters(model: torch.nn.Module) -> ParameterReport:
    """파라미터·버퍼를 각 저장 텐서의 첫 등장만 집계한다."""
    if not isinstance(model, torch.nn.Module):
        raise ValueError("model은 torch.nn.Module이어야 합니다.")

    seen_parameter_ids: set[int] = set()
    seen_parameter_storage: set[tuple[int, tuple[int, ...], tuple[int, ...]]] = set()
    active = frozen = active_bytes = frozen_bytes = duplicate_removed = 0

    for _, parameter in model.named_parameters(recurse=True, remove_duplicate=False):
        identity = id(parameter)
        if identity in seen_parameter_ids:
            duplicate_removed += 1
            continue
        seen_parameter_ids.add(identity)
        numel = parameter.numel()
        if numel > 0:
            key = (
                parameter.data_ptr(),
                tuple(parameter.shape),
                tuple(parameter.stride()),
            )
            if key in seen_parameter_storage:
                duplicate_removed += 1
                continue
            seen_parameter_storage.add(key)

        byte_count = numel * parameter.element_size()
        if parameter.requires_grad:
            active += numel
            active_bytes += byte_count
        else:
            frozen += numel
            frozen_bytes += byte_count

    seen_buffer_ids: set[int] = set()
    seen_buffer_storage: set[tuple[int, tuple[int, ...], tuple[int, ...]]] = set()
    buffer_count = buffer_bytes = 0
    for _, buffer in model.named_buffers(recurse=True, remove_duplicate=False):
        identity = id(buffer)
        if identity in seen_buffer_ids:
            duplicate_removed += 1
            continue
        seen_buffer_ids.add(identity)
        numel = buffer.numel()
        if numel > 0:
            key = (buffer.data_ptr(), tuple(buffer.shape), tuple(buffer.stride()))
            if key in seen_buffer_storage:
                duplicate_removed += 1
                continue
            seen_buffer_storage.add(key)
        buffer_count += numel
        buffer_bytes += numel * buffer.element_size()

    total = active + frozen
    total_bytes = active_bytes + frozen_bytes
    return ParameterReport(
        active=active,
        frozen=frozen,
        total=total,
        active_bytes=active_bytes,
        frozen_bytes=frozen_bytes,
        total_bytes=total_bytes,
        buffer_count=buffer_count,
        buffer_bytes=buffer_bytes,
        duplicate_removed=duplicate_removed,
        within_param_limit=total <= PARAM_COUNT_LIMIT,
        within_weight_limit=total_bytes <= WEIGHT_BYTES_LIMIT,
    )


class ResourceProfiler:
    """모델 및 실행의 자원 계측기."""

    def __init__(self, model: torch.nn.Module | None = None) -> None:
        self.model = model

    def profile_parameters(self) -> ParameterReport:
        """모델 파라미터와 버퍼의 크기를 보고한다."""
        if self.model is None:
            raise ValueError("파라미터 계측에는 model이 필요합니다.")
        return _profile_parameters(self.model)

    def measure_flops(self, *inputs: Any) -> FlopsReport:
        """초기화된 모델의 FLOPs를 계측한다."""
        if self.model is None:
            raise ValueError("FLOPs 계측에는 model이 필요합니다.")
        return measure_flops(self.model, inputs)

    def measure_storage(
        self,
        weights_path: str | os.PathLike[str] | None = None,
        memory_path: str | os.PathLike[str] | None = None,
        memory_path_after: str | os.PathLike[str] | None = None,
        experiences: int = 1,
        checkpoint_path: str | os.PathLike[str] | None = None,
        quarantine_path: str | os.PathLike[str] | None = None,
    ) -> StorageReport:
        """저장량 측정을 모듈 함수에 위임한다."""
        return measure_storage(
            weights_path=weights_path,
            memory_path=memory_path,
            memory_path_after=memory_path_after,
            experiences=experiences,
            checkpoint_path=checkpoint_path,
            quarantine_path=quarantine_path,
        )

    def measure_peak(
        self,
        fn: Callable[..., Any],
        *args: Any,
        warmup_runs: int = MIN_WARMUP_RUNS,
        sync: bool = True,
        device: str | None = None,
    ) -> PeakReport:
        """peak memory 측정을 모듈 함수에 위임한다."""
        return measure_peak(
            fn,
            *args,
            warmup_runs=warmup_runs,
            sync=sync,
            device=device,
        )

    def measure_experience_cost(
        self,
        fn: Callable[..., Any],
        *args: Any,
        update_count: int = 1,
        flops: int | None = None,
        warmup_runs: int = MIN_WARMUP_RUNS,
        sync: bool = True,
    ) -> ExperienceCostReport:
        """경험당 비용 측정을 모듈 함수에 위임한다."""
        return measure_experience_cost(
            fn,
            *args,
            update_count=update_count,
            flops=flops,
            warmup_runs=warmup_runs,
            sync=sync,
        )


__all__ = [
    "MIN_WARMUP_RUNS",
    "PARAM_COUNT_LIMIT",
    "WEIGHT_BYTES_LIMIT",
    "ExperienceCostReport",
    "FlopsReport",
    "ParameterReport",
    "PeakReport",
    "ResourceProfiler",
    "StorageReport",
    "measure_experience_cost",
    "measure_flops",
    "measure_peak",
    "measure_storage",
]
