"""TC-U-14 (REQ-P0-09) — 자원 계측 경계."""

import torch
import pytest
from torch import nn

from foveacore.evaluation.cost import (
    ResourceProfiler,
    measure_experience_cost,
    measure_flops,
    measure_peak,
    measure_storage,
)


def test_weight_tied_parameters_dedup():
    class TiedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.left = nn.Linear(4, 2, bias=False)
            self.right = nn.Linear(4, 2, bias=False)
            self.right.weight = self.left.weight

    model = TiedModel()
    report = ResourceProfiler(model).profile_parameters()
    unique_numel = sum(parameter.numel() for parameter in model.parameters())

    assert report.total == report.active + report.frozen
    assert report.duplicate_removed == 1
    assert report.total == unique_numel
    assert report.within_param_limit is True
    assert report.within_weight_limit is True


def test_view_shared_storage_dedup():
    class SharedViewModel(nn.Module):
        def __init__(self):
            super().__init__()
            p1 = nn.Parameter(torch.zeros(8))
            self.p1 = p1
            self.p2 = nn.Parameter(p1.detach())

    report = ResourceProfiler(SharedViewModel()).profile_parameters()

    assert report.total == report.active + report.frozen
    assert report.duplicate_removed == 1
    assert report.total == 8


def test_buffers_reported_separately():
    class ParameterAndBufferModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(4))
            self.register_buffer("running_state", torch.zeros(6))

    model = ParameterAndBufferModel()
    report = ResourceProfiler(model).profile_parameters()
    buffer = model.running_state

    assert report.buffer_count == buffer.numel()
    assert report.buffer_bytes == buffer.numel() * buffer.element_size()
    assert report.total == model.weight.numel()
    assert report.total != model.weight.numel() + report.buffer_count
    assert report.total == report.active + report.frozen


def test_frozen_and_active_split_q_das_model():
    class QDASModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(3, 2, bias=False)
            self.das = nn.Linear(4, 2, bias=False)
            self.q.requires_grad_(False)

    model = QDASModel()
    report = ResourceProfiler(model).profile_parameters()
    q_numel = sum(parameter.numel() for parameter in model.q.parameters())
    das_numel = sum(parameter.numel() for parameter in model.das.parameters())
    q_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.q.parameters()
    )
    das_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.das.parameters()
    )

    assert report.frozen == q_numel
    assert report.active == das_numel
    assert report.frozen_bytes == q_bytes
    assert report.active_bytes == das_bytes
    assert report.total == report.active + report.frozen
    assert report.within_param_limit is True
    assert report.within_weight_limit is True


def test_over_limit_meta_model_flagged():
    class LargeMetaModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(
                torch.empty(1_100_000_000, device="meta")
            )

    report = ResourceProfiler(LargeMetaModel()).profile_parameters()

    assert report.total == report.active + report.frozen == 1_100_000_000
    assert report.total_bytes == 4_400_000_000
    assert report.within_param_limit is False
    assert report.within_weight_limit is False


def test_measure_storage_files_and_growth(tmp_path):
    # AC P0-09-02: 저장소 크기와 경험당 증가량 검증.
    weights = tmp_path / "weights.bin"
    memory_initial = tmp_path / "memory-initial.json"
    memory_after = tmp_path / "memory-after.json"
    checkpoint = tmp_path / "checkpoint.bin"
    weights.write_bytes(b"w" * 100)
    memory_initial.write_bytes(b"m" * 50)
    memory_after.write_bytes(b"m" * 90)
    checkpoint.write_bytes(b"c" * 200)

    report = measure_storage(
        weights_path=weights,
        memory_path=memory_initial,
        memory_path_after=memory_after,
        experiences=4,
        checkpoint_path=checkpoint,
    )

    assert report.weights_bytes == 100
    assert report.memory_initial_bytes == 50
    assert report.memory_bytes_per_experience == 10.0
    assert report.checkpoint_bytes == 200
    assert report.quarantine_bytes is None


def test_measure_storage_invalid_experiences():
    with pytest.raises(ValueError):
        measure_storage(experiences=0)


def test_measure_peak_cpu_and_warmup_validation():
    # AC P0-09-03: CPU peak 계측과 최소 warmup 검증.
    report = measure_peak(
        lambda: [torch.zeros(1000) for _ in range(10)],
        warmup_runs=3,
    )

    assert report.peak_ram_bytes > 0
    assert report.peak_vram_bytes is None
    assert report.synced is False
    assert report.warmup_runs == 3

    with pytest.raises(ValueError):
        measure_peak(lambda: None, warmup_runs=2)


def test_measure_experience_cost_and_flops_validation():
    # AC P0-09-04: 경험 비용 계측과 FLOPs 입력·결과 검증.
    report = measure_experience_cost(
        lambda: sum(i * i for i in range(1000)),
        update_count=2,
        flops=24,
        warmup_runs=3,
    )

    assert report.wall_clock_seconds >= 0.0
    assert report.update_count == 2
    assert report.flops == 24

    with pytest.raises(ValueError):
        measure_experience_cost(lambda: None, update_count=0)

    flops_report = measure_flops(nn.Linear(4, 3), (torch.randn(2, 4),))
    assert flops_report.total_flops == 24
    assert flops_report.unsupported_ops == ()

    with pytest.raises(ValueError):
        measure_flops("not a module", torch.randn(2, 4))
    with pytest.raises(ValueError):
        measure_flops(nn.Linear(4, 3), ())
