"""Bounded follow-on CPU tests; run after pilot, sequentially."""

import json
import subprocess
from pathlib import Path

import yaml

root = Path(__file__).resolve().parents[1]
config = yaml.safe_load((root / "configs/experiments/a6.yaml").read_text())
config.update(steps=10, max_seconds=180, run="runs/custom_a6_smoke")
(root / "configs/custom_smoke.yaml").write_text(yaml.safe_dump(config))
commands = [
    ["train", "--config", "configs/custom_smoke.yaml"],
    [
        "profile",
        "--device",
        "cpu",
        "--patch-size",
        "256",
        "--steps",
        "3",
        "--run",
        "runs/cpu_256_validation",
    ],
    [
        "generate",
        "--checkpoint",
        "runs/cpu_tiny/checkpoint.pt",
        "--policy",
        "rare",
        "--count",
        "12",
    ],
    ["quality-check"],
    ["export-dataset", "--format", "coco", "--include-review"],
    ["export-dataset", "--format", "yolo", "--include-review"],
    [
        "generate",
        "--checkpoint",
        "runs/cpu_tiny/checkpoint.pt",
        "--policy",
        "unseen",
        "--count",
        "12",
        "--destination",
        "artifacts/unseen",
    ],
    [
        "generate",
        "--checkpoint",
        "runs/custom_a6_smoke/checkpoint.pt",
        "--policy",
        "hybrid",
        "--count",
        "4",
        "--destination",
        "artifacts/custom",
    ],
    [
        "generate",
        "--checkpoint",
        "runs/custom_a6_smoke/checkpoint.pt",
        "--policy",
        "novel_morphology",
        "--count",
        "4",
        "--destination",
        "artifacts/novel",
    ],
    ["validate-data"],
    ["profile", "--device", "cuda", "--patch-size", "128"],
    ["profile", "--device", "cuda", "--patch-size", "256"],
]
results = []
for i, args in enumerate(commands):
    p = subprocess.run(
        [str(root / ".venv/bin/hcgan"), *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    (root / f"reports/stage_{i:02d}.log").write_text(p.stdout + p.stderr)
    results.append(
        {
            "command": "hcgan " + " ".join(args),
            "exit_code": p.returncode,
            "log": f"reports/stage_{i:02d}.log",
        }
    )
    print(i, args[0], p.returncode, flush=True)
(root / "reports/cli_execution_results.json").write_text(json.dumps(results, indent=2))
