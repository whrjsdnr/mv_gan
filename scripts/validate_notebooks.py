"""Execute notebook code cells with the real workspace and Agg backend; no Jupyter required."""

import contextlib
import io
import json
import os
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ["MPLCONFIGDIR"] = str(Path.cwd() / ".cache/matplotlib")
import matplotlib.pyplot as plt

from hcgan.common import output

results = []
for path in sorted(Path("notebooks").glob("*.ipynb")):
    namespace = {"__name__": "__notebook__"}
    log = io.StringIO()
    plots = [0]

    def save_show(*args, plots=plots, path=path, **kwargs):
        plots[0] += 1
        plt.savefig(output(f"artifacts/notebooks/{path.stem}_{plots[0]}.png"))
        plt.close("all")

    plt.show = save_show
    with contextlib.redirect_stdout(log):
        for cell in json.loads(path.read_text())["cells"]:
            if cell["cell_type"] == "code":
                exec(compile("".join(cell["source"]), str(path), "exec"), namespace)  # noqa: S102
    results.append(
        {"path": str(path), "status": "EXECUTED", "plots": plots[0], "stdout": log.getvalue()}
    )
Path("reports/notebook_validation.json").write_text(json.dumps(results, indent=2))
print("Executed", len(results), "notebooks")
