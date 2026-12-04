"""REQ-P0-10 smoke-baseline artifact integration tests."""

import json
from pathlib import Path

import numpy as np

import foveacore.__main__ as cli
from foveacore.evaluation.artifacts import is_git_dirty

_PROJECT_ROOT = Path(cli.__file__).resolve().parents[2]


def _synthetic_smoke_data():
    images = np.zeros((210, 28, 28), dtype=np.float32)
    labels = np.repeat(np.arange(10), 21)
    support_entries = []
    query_entries = []
    for class_id in range(10):
        for offset in range(21):
            index = class_id * 21 + offset
            images[index, :, class_id] = 1.0
            entry = {"sample_id": f"mn-train-{index}"}
            if offset == 0:
                support_entries.append(entry)
            else:
                query_entries.append(entry)
    return images, labels, support_entries, query_entries


def test_smoke_baseline_writes_standard_artifacts(tmp_path, monkeypatch, capsys):
    images, labels, support_entries, query_entries = _synthetic_smoke_data()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        cli,
        "load_mnist",
        lambda _raw_dir: (images, labels, np.empty((0,)), np.empty((0,))),
    )
    monkeypatch.setattr(
        cli,
        "load_split_manifest",
        lambda path: {
            "entries": support_entries if "support_pool" in str(path) else query_entries
        },
    )

    assert cli._run_smoke_baseline(tmp_path / "data", 1) == 0
    output = capsys.readouterr().out
    assert "B0: accuracy=" in output
    assert "B1: accuracy=" in output
    assert "stop_reason=N/A" in output
    assert "artifacts:" in output

    run_dirs = list((tmp_path / "artifacts").iterdir())
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    required = {
        "manifest.json",
        "config.yaml",
        "metrics.csv",
        "arrays/smoke_metrics.npz",
        "figures/smoke.png",
        "figures/smoke.svg",
        "traces/inference.jsonl",
        "traces/learning.jsonl",
        "report.html",
        "summary.json",
        "memory.json",
        "checkpoint.pt",
    }
    assert required <= {
        path.relative_to(run_dir).as_posix()
        for path in run_dir.rglob("*")
        if path.is_file()
    }

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_status"] == "SUCCESS"
    assert manifest["failure_reason"] is None
    assert manifest["git_dirty"] == is_git_dirty(_PROJECT_ROOT)
    assert set(manifest["seeds"]) == {
        "split_seed",
        "episode_seed",
        "generator_seed",
        "model_seed",
        "stream_order_seed",
    }
    assert manifest["smoke"]["scope"] == "quick_smoke"
    assert manifest["smoke"]["episodes"] == 1
    assert manifest["nan_check"] == {"passed": True, "count": 0}
    assert manifest["environment"]["python"]
    assert manifest["resources"]["wall_clock_seconds"] >= 0

    trace = [
        json.loads(line)
        for line in (run_dir / "traces/inference.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(trace) == 1
    assert trace[0]["stop_reason"] == "N/A"
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["B0"]["nan"] == summary["B1"]["nan"] == 0
    assert summary["nan_count"] == 0


def test_smoke_baseline_records_failed_run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def invalid_data(_raw_dir):
        raise ValueError("invalid synthetic data")

    monkeypatch.setattr(cli, "load_mnist", invalid_data)

    assert cli._run_smoke_baseline(tmp_path / "bad-data", 1) == 1
    assert "ERROR: invalid synthetic data" in capsys.readouterr().out

    run_dirs = list((tmp_path / "artifacts").iterdir())
    assert len(run_dirs) == 1
    manifest = json.loads(
        (run_dirs[0] / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["run_status"] == "FAILED"
    assert "invalid synthetic data" in manifest["failure_reason"]
