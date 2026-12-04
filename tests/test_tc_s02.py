"""TC-S-02: fresh-process CUDA determinism and resource profiling."""

import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch


_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run_cuda_script(source: str, out_json_path: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    env["TC_S02_OUTPUT_JSON"] = str(out_json_path)
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(source)],
        cwd=_PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _run_once(out_json_path: Path) -> dict:
    source = """
        import hashlib
        import json
        import os
        from pathlib import Path
        import time

        import numpy as np
        import torch

        from foveacore.baselines.hog_knn import HOGKNNBaseline
        from foveacore.baselines.pixel_knn import PixelKNNBaseline
        from foveacore.core.contracts import BlindSample, make_image_provenance
        from foveacore.data.sampler import EpisodeSampler
        from foveacore.evaluation.cost import ResourceProfiler
        from foveacore.utils.seed import DEFAULT_SEEDS, apply_seeds, initialize_gpu_runtime

        def run_once(out_json_path):
            apply_seeds()
            initialize_gpu_runtime(model_seed=DEFAULT_SEEDS["model_seed"])
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_default_dtype(torch.float32)

            env = {
                "gpu_name": torch.cuda.get_device_name(0),
                "cuda_version": torch.version.cuda,
                "precision": "fp32",
            }
            rng = np.random.default_rng(DEFAULT_SEEDS["generator_seed"])

            def make_sample(sample_id, image):
                return BlindSample(
                    sample_id=sample_id,
                    image=image,
                    stroke_clue_available=True,
                    provenance=make_image_provenance(
                        original_hw=(28, 28),
                        processed_hw=(28, 28),
                        preprocess_profile_id="mnist-f3-v1",
                        image_sha256=hashlib.sha256(sample_id.encode()).hexdigest(),
                    ),
                )

            concepts = (0, 1, 2)
            support_candidates = {}
            support_labels = {}
            query_candidates = []
            for concept in concepts:
                supports = []
                for index in range(4):
                    sample_id = f"support-{concept}-{index}"
                    sample = make_sample(
                        sample_id, rng.random((28, 28), dtype=np.float32)
                    )
                    supports.append(sample)
                    support_labels[sample_id] = concept
                support_candidates[concept] = supports
                for index in range(2):
                    sample_id = f"query-{concept}-{index}"
                    query_candidates.append(
                        make_sample(
                            sample_id, rng.random((28, 28), dtype=np.float32)
                        )
                    )

            episode = EpisodeSampler(
                seed=DEFAULT_SEEDS["episode_seed"]
            ).sample(concepts, support_candidates, query_candidates)
            support_samples = [
                (sample, support_labels[sample.sample_id])
                for sample in episode.support.values()
            ]
            query_samples = list(episode.query)
            sample_ids = {
                "support": [sample.sample_id for sample, _ in support_samples],
                "query": [sample.sample_id for sample in query_samples],
            }
            episode_id = hashlib.sha256(
                json.dumps(sample_ids, sort_keys=True).encode()
            ).hexdigest()

            predictions = {}
            for name, baseline in (
                ("B0", PixelKNNBaseline()),
                ("B1", HOGKNNBaseline()),
            ):
                baseline.fit(support_samples)
                predictions[name] = [
                    baseline.predict(sample) for sample in query_samples
                ]

            generator = torch.Generator(device="cuda")
            generator.manual_seed(DEFAULT_SEEDS["model_seed"])
            left = torch.rand(
                (64, 64), device="cuda", dtype=torch.float32, generator=generator
            )
            right = torch.rand(
                (64, 64), device="cuda", dtype=torch.float32, generator=generator
            )

            def workload():
                return torch.matmul(left, right) + left

            output = workload()
            torch.cuda.synchronize()
            gpu_values = output.detach().cpu().reshape(-1).tolist()

            peak = ResourceProfiler().measure_peak(
                workload, warmup_runs=3, sync=True, device="cuda"
            )
            for _ in range(3):
                workload()
            torch.cuda.synchronize()
            latencies_ms = []
            for _ in range(5):
                torch.cuda.synchronize()
                start = time.perf_counter()
                workload()
                torch.cuda.synchronize()
                latencies_ms.append((time.perf_counter() - start) * 1000)

            result = {
                "env": env,
                "episode_id": episode_id,
                "sample_ids": sample_ids,
                "predictions": predictions,
                "gpu_values": gpu_values,
                "latencies_ms": latencies_ms,
                "peak_vram_bytes": peak.peak_vram_bytes,
                "peak_ram_bytes": peak.peak_ram_bytes,
            }
            Path(out_json_path).write_text(
                json.dumps(result, sort_keys=True), encoding="utf-8"
            )

        run_once(os.environ["TC_S02_OUTPUT_JSON"])
    """
    completed = _run_cuda_script(source, out_json_path)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return json.loads(out_json_path.read_text(encoding="utf-8"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_tc_s02_fresh_process_reproducibility_and_resource_profile(tmp_path):
    first = _run_once(tmp_path / "run-1.json")
    second = _run_once(tmp_path / "run-2.json")

    max_abs_difference = float(
        np.max(
            np.abs(
                np.asarray(first["gpu_values"], dtype=np.float64)
                - np.asarray(second["gpu_values"], dtype=np.float64)
            )
        )
    )
    comparison = {
        "environment_match": (
            first["env"]["gpu_name"] == second["env"]["gpu_name"]
            and first["env"]["cuda_version"] == second["env"]["cuda_version"]
            and first["env"]["precision"] == second["env"]["precision"] == "fp32"
        ),
        "episode_id_match": first["episode_id"] == second["episode_id"],
        "sample_ids_match": first["sample_ids"] == second["sample_ids"],
        "predictions_match": first["predictions"] == second["predictions"],
        "gpu_values_allclose": bool(
            np.allclose(
                first["gpu_values"],
                second["gpu_values"],
                atol=1e-6,
                rtol=1e-5,
            )
        ),
        "gpu_values_max_abs_difference": max_abs_difference,
        "peak_vram_bytes": [
            first["peak_vram_bytes"],
            second["peak_vram_bytes"],
        ],
        "peak_ram_bytes": [first["peak_ram_bytes"], second["peak_ram_bytes"]],
        "latency_counts": [
            len(first["latencies_ms"]),
            len(second["latencies_ms"]),
        ],
        "runs": [first, second],
    }
    (tmp_path / "comparison.json").write_text(
        json.dumps(comparison, indent=2, sort_keys=True), encoding="utf-8"
    )

    assert comparison["environment_match"]
    assert comparison["episode_id_match"]
    assert comparison["sample_ids_match"]
    assert comparison["predictions_match"]
    assert comparison["gpu_values_allclose"]
    assert all(value > 0 for value in comparison["peak_vram_bytes"])
    assert all(value > 0 for value in comparison["peak_ram_bytes"])
    assert all(count >= 1 for count in comparison["latency_counts"])
