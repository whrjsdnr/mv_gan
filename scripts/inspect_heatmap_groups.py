"""Document each preserved presence-v2 group without reinterpreting PNGs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

root = Path.home() / "MV/outputs/windows_preserved_20261111_v1"
keys = json.loads((root / "heatmap_groups.json").read_text())
summary = pd.read_csv(root / "heatmap_summary.csv")
rows = []
for name in ["occupancy_known", "occupancy_positive", "presence_count", "observation_count"]:
    a = np.load(root / f"{name}.npy", mmap_mode="r", allow_pickle=False)
    for i, (category, defect, view) in enumerate(keys):
        row = summary[
            (summary.category == category)
            & (summary.defect_type == defect)
            & (summary.view == view)
        ].iloc[0]
        finite = a[i][np.isfinite(a[i])]
        rows.append(
            {
                "path": str(root / f"{name}.npy"),
                "format": "NPY",
                "array": name,
                "group_index": i,
                "category": category,
                "view": view,
                "defect_type": defect,
                "shape": str(a[i].shape),
                "dtype": str(a.dtype),
                "minimum": float(finite.min()) if finite.size else None,
                "maximum": float(finite.max()) if finite.size else None,
                "split": "prior windows-project Train NG",
                "original_coordinates": "normalized full image",
                "crop_coordinates": "NONE",
                "roi_normalization": "NONE",
                "observation_counts": "observation_count.npy + summary",
                "n_known": int(row.n_known),
                "n_unknown": int(row.n_unknown),
                "unknown_policy": "excluded denominator; known0 NaN",
                "generator": str(root.parents[1] / "mv_analysis/presence_heatmaps.py"),
                "reproducible": "source/code available; not globally rerun",
            }
        )
Path("reports/heatmap_group_inventory.csv").write_text(pd.DataFrame(rows).to_csv(index=False))
print(len(rows))
