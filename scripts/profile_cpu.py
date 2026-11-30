"""Sequential real-data runs; no concurrent CPU benchmark workers."""

import json
import os
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
for threads in [2, 4, 6]:
    env = dict(
        os.environ,
        OMP_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS="1",
    )
    with (root / f"reports/profile_threads_{threads}.log").open("w") as f:
        subprocess.run(
            [
                str(root / ".venv/bin/hcgan"),
                "profile",
                "--device",
                "cpu",
                "--patch-size",
                "64",
                "--threads",
                str(threads),
                "--steps",
                "10",
                "--run",
                f"runs/profile_clean_t{threads}",
            ],
            cwd=root,
            env=env,
            stdout=f,
            check=True,
        )
rows = []
for threads in [2, 4, 6]:
    rows.append(json.loads((root / f"runs/profile_clean_t{threads}/summary.json").read_text()))
(root / "reports/cpu_thread_comparison.json").write_text(json.dumps(rows, indent=2))
print([(r["threads"], r["mean_step_seconds"], r["max_rss_mb"]) for r in rows])
