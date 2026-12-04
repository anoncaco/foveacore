"""TC-S-01: failure recovery scenarios must leave a failed-run manifest."""

from __future__ import annotations

import json
import os
import pwd
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from foveacore.evaluation.artifacts import ArtifactWriter


PROJECT_ROOT = Path(__file__).resolve().parents[1]

_RUNNER = r'''
import json
import os
import shutil
import stat
import sys
from pathlib import Path

from foveacore.evaluation.artifacts import ArtifactWriter

scenario, root_arg = sys.argv[1:3]
root = Path(root_arg)
work = Path.cwd()
writer = ArtifactWriter(work / "artifacts", scenario, workdir=work)

def execute_scenario():
    if scenario == "corrupt-data":
        from foveacore.data.splits import load_split_manifest
        damaged = work / "split_manifest_v1.json"
        damaged.write_bytes(b"\xff\x00{")
        load_split_manifest(damaged)
    elif scenario == "invalid-yaml":
        import yaml
        source = root / "configs" / "phase0.yaml"
        damaged = work / "phase0.yaml"
        shutil.copyfile(source, damaged)
        with damaged.open("a", encoding="utf-8") as stream:
            stream.write("\ninvalid_tc_s01: [\n")
        yaml.safe_load(damaged.read_text(encoding="utf-8"))
    elif scenario == "duplicate-support":
        from foveacore.data.sampler import EpisodeSampler
        EpisodeSampler(seed=0).sample(
            ["concept"],
            {"concept": [{"sample_id": "same"}, {"sample_id": "same"}]},
            [],
        )
    elif scenario == "sealed-label-access":
        from foveacore.data.seal_guard import SealGuard, SealGuardError
        try:
            SealGuard.assert_access(
                None,
                phase=5,
                execution_mode="TRAIN",
                split_name="official_test",
                evaluation_grant=None,
                verification_record=None,
            )
        except SealGuardError:
            raise
        raise AssertionError("unauthorized sealed-label access was not blocked")
    elif scenario == "infer-mutation":
        import torch
        from foveacore.core.exceptions import StateMutationError
        from foveacore.core.guards import ReadOnlyInferenceGuard
        model = torch.nn.Linear(1, 1)
        try:
            with ReadOnlyInferenceGuard().infer(model, work / "memory.json"):
                with torch.no_grad():
                    model.weight.add_(1)
        except StateMutationError:
            raise
        raise AssertionError("INFER parameter mutation was not blocked")
    elif scenario == "storage-io":
        run_dir = writer.run_dir
        original_mode = stat.S_IMODE(run_dir.stat().st_mode)
        try:
            run_dir.chmod(0o555)
            writer.write_artifact("io_probe.txt", "must fail")
        finally:
            run_dir.chmod(original_mode | stat.S_IWUSR)
    elif scenario == "nan-inf":
        import numpy as np
        from foveacore.data.mnist import validate_mnist_data
        bad_images = np.array([[[np.nan, np.inf]]], dtype=np.float32)
        labels = np.zeros((1,), dtype=np.uint8)
        try:
            validate_mnist_data(bad_images, labels, bad_images, labels)
        except ValueError as exc:
            if "NaN/Inf" not in str(exc):
                raise
            raise
        raise AssertionError("NaN/Inf image data was not detected")
    else:
        raise ValueError(f"unknown scenario: {scenario}")

try:
    execute_scenario()
except Exception as exc:
    expected = {
        "corrupt-data": ("UnicodeDecodeError", "JSONDecodeError"),
        "invalid-yaml": ("ParserError", "ScannerError", "YAMLError"),
        "duplicate-support": ("ValueError",),
        "sealed-label-access": ("SealGuardError",),
        "infer-mutation": ("StateMutationError",),
        "storage-io": ("PermissionError", "OSError"),
        "nan-inf": ("ValueError",),
    }[scenario]
    if not any(cls.__name__ in expected for cls in type(exc).__mro__):
        print(f"unexpected {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
    writer.record_failure(f"{scenario}: {type(exc).__name__}: {exc}")
    sys.exit(1)
else:
    print(f"{scenario} unexpectedly succeeded", file=sys.stderr)
    sys.exit(0)
'''


def _nobody_credentials():
    if os.geteuid() != 0:
        return None
    try:
        account = pwd.getpwnam("nobody")
    except KeyError:
        return None

    def drop_privileges():
        os.setgroups([])
        os.setgid(account.pw_gid)
        os.setuid(account.pw_uid)

    return drop_privileges


def _run_scenario(case_root: Path, scenario: str, *, optimized: bool = False):
    script = case_root / "tc_s01_runner.py"
    script.write_text(_RUNNER, encoding="utf-8")
    command = [sys.executable]
    if optimized:
        command.append("-O")
    command.extend([str(script), scenario, str(PROJECT_ROOT)])
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(PROJECT_ROOT), env.get("PYTHONPATH", "")]
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    preexec_fn = None
    if scenario == "storage-io" and os.geteuid() == 0:
        case_root.chmod(0o755)
        preexec_fn = _nobody_credentials()
    return subprocess.run(
        command,
        cwd=case_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        preexec_fn=preexec_fn,
    )


@pytest.mark.parametrize(
    ("scenario", "optimized"),
    [
        ("corrupt-data", False),
        ("invalid-yaml", False),
        ("duplicate-support", False),
        ("sealed-label-access", False),
        ("infer-mutation", False),
        ("storage-io", False),
        ("nan-inf", False),
        ("nan-inf", True),
    ],
    ids=[
        "corrupt-data",
        "invalid-yaml",
        "duplicate-support",
        "sealed-label-access",
        "infer-mutation",
        "storage-io",
        "nan-inf",
        "nan-inf-python-O",
    ],
)
def test_tc_s01_records_failed_manifest(tmp_path, scenario, optimized):
    if scenario == "storage-io" and os.geteuid() == 0:
        with tempfile.TemporaryDirectory(
            prefix="fovea-tc-s01-", dir="/tmp/opencode"
        ) as directory:
            case_root = Path(directory)
            result = _run_scenario(case_root, scenario, optimized=optimized)
            run_dir = case_root / "artifacts" / scenario
            _assert_failed_run(result, run_dir)
        return

    result = _run_scenario(tmp_path, scenario, optimized=optimized)
    run_dir = tmp_path / "artifacts" / scenario
    _assert_failed_run(result, run_dir)


def _assert_failed_run(result, run_dir: Path):
    assert result.returncode != 0, (
        f"runner unexpectedly succeeded\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    manifest_path = run_dir / "manifest.json"
    assert manifest_path.is_file(), result.stderr
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["run_status"] == "FAILED"
    assert isinstance(manifest["failure_reason"], str)
    assert manifest["failure_reason"].strip()


def test_record_failure_preserves_existing_manifest_and_artifacts(tmp_path):
    writer = ArtifactWriter(tmp_path / "artifacts", "atomic-preserve", workdir=tmp_path)
    writer.write_artifact("metrics.csv", "epoch,score\n1,0.75\n")
    writer.write_manifest(
        {
            "run_status": "COMPLETED",
            "active_artifact": "metrics.csv",
            "metadata": {"seed": 17},
        }
    )
    previous_metrics = (writer.run_dir / "metrics.csv").read_bytes()

    writer.record_failure("simulated failure after prior successful output")

    manifest = json.loads(
        (writer.run_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["run_status"] == "FAILED"
    assert manifest["failure_reason"]
    assert manifest["active_artifact"] == "metrics.csv"
    assert manifest["metadata"] == {"seed": 17}
    assert (writer.run_dir / "metrics.csv").read_bytes() == previous_metrics
