"""실제 데이터 경로와 관측 조건으로 팀 CLI를 검사합니다. 가상 데이터셋은 만들지 않습니다."""

import json
import os
import subprocess
from pathlib import Path

from hcgan.cli import parser
from hcgan.common import ROOT

root = str(Path.home() / "MV/dataset")
commands = [
    (["spatial", "doctor"], 0),
    (["spatial", "analyze-multiview", "--data-root", root], 0),
    (["spatial", "analyze-visibility"], 0),
    (["spatial", "analyze-correspondence"], 3),
    (["spatial", "preview-sampling"], 0),
    (["spatial", "preview-projection", "--provider", "mock", "--data-root", root], 0),
    (["spatial", "export-conditions", "--provider", "existing", "--data-root", root], 0),
    (["generative", "doctor"], 0),
    (
        [
            "generative",
            "validate-input",
            "--provider",
            "existing",
            "--conditions",
            "artifacts/team/spatial_conditions.json",
            "--data-root",
            root,
        ],
        0,
    ),
    (
        [
            "generative",
            "preview",
            "--provider",
            "existing",
            "--generator",
            "mock",
            "--data-root",
            root,
        ],
        0,
    ),
    (["integration", "validate-contracts", "--provider", "existing", "--data-root", root], 0),
    (["integration", "validate-fixtures", "--data-root", root], 0),
    (
        [
            "integration",
            "smoke-test",
            "--provider",
            "existing",
            "--generator",
            "existing",
            "--checkpoint",
            "runs/cpu_pilot_validated/checkpoint.pt",
            "--data-root",
            root,
        ],
        0,
    ),
    (["integration", "smoke-test", "--provider", "real", "--generator", "real"], 3),
    (["generative", "validate-input", "--provider", "mock"], 2),
]
results = []
for i, (args, expected) in enumerate(commands):
    p = subprocess.run(
        [str(ROOT / ".venv/bin/hcgan"), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    (ROOT / f"reports/integration/team_cli_{i:02d}.log").write_text(p.stdout + p.stderr)
    results.append(
        {
            "command": "hcgan " + " ".join(args),
            "exit_code": p.returncode,
            "expected": expected,
            "passed": p.returncode == expected,
        }
    )
    print(i, args[:2], p.returncode, flush=True)
help_results = []
choices = parser()._subparsers._group_actions[0].choices
for group in ["spatial", "generative", "integration"]:
    sub = choices[group]._subparsers._group_actions[0].choices
    for name in sub:
        p = subprocess.run(
            ["uv", "run", "--offline", "hcgan", group, name, "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
            env=dict(os.environ, UV_CACHE_DIR=str(ROOT / ".uv-cache")),
        )
        help_results.append({"command": f"hcgan {group} {name} --help", "exit_code": p.returncode})
(ROOT / "reports/integration/team_cli_validation.json").write_text(
    json.dumps({"executions": results, "help": help_results}, indent=2)
)
if not all(r["passed"] for r in results) or any(r["exit_code"] != 0 for r in help_results):
    raise SystemExit(1)
