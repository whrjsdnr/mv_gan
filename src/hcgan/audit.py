"""Bounded asset discovery excluding source images, weights and vendor trees."""

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .common import dump, output, sha
from .data import DEFAULT_METADATA, DEFAULT_TAXONOMY, table

PATTERN = re.compile(
    r"heatmap|occupancy|brightness|image_mask_pairs|bbox|crop|manifest|class.*(141|111)|class_mapping|project_split",
    re.IGNORECASE,
)
PRUNE = {
    ".git",
    ".venv",
    "node_modules",
    ".uv-cache",
    "__pycache__",
    "dataset",
    "weights",
    "checkpoints",
    "owner_sources_v1",
    "model_sources_20261112_v1",
    "real-iad-backup",
}


def discover(root):
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Source root missing: {root}")
    rows = []
    for base, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in PRUNE and not x.startswith(".")]
        if len(Path(base).relative_to(root).parts) >= 6:
            dirs[:] = []
        for name in files:
            p = Path(base) / name
            if not PATTERN.search(name) or p.suffix.lower() not in {
                ".npy",
                ".npz",
                ".png",
                ".csv",
                ".json",
                ".py",
                ".md",
                ".yaml",
                ".yml",
                ".ipynb",
                ".parquet",
                ".sqlite",
            }:
                continue
            kind = (
                "GT_MASK"
                if (
                    "occupancy" in name
                    or "presence_heatmaps" in name
                    or "windows_preserved" in str(p)
                )
                else "UNCLASSIFIED"
            )
            if any(x in str(p).lower() for x in ["hvq", "rtdetr", "3d", "surface"]):
                kind = "MODEL_OR_GUI_REQUIRES_AUDIT"
            row = {
                "path": str(p),
                "format": p.suffix,
                "bytes": p.stat().st_size,
                "kind": kind,
                "shape": "",
                "dtype": "",
                "minimum": "",
                "maximum": "",
                "nan_count": "",
                "numeric": False,
            }
            if p.suffix == ".npy" and ("occupancy" in name or "count" in name):
                a = np.load(p, allow_pickle=False, mmap_mode="r")
                row.update(
                    shape=str(a.shape),
                    dtype=str(a.dtype),
                    minimum=float(np.nanmin(a)),
                    maximum=float(np.nanmax(a)),
                    nan_count=int(np.isnan(a).sum()),
                    numeric=True,
                )
            rows.append(row)
    pd.DataFrame(rows).to_csv(output("reports/existing_asset_inventory.csv"), index=False)
    arrays = [r for r in rows if r["numeric"]]
    heat = root / "outputs/windows_preserved_20261111_v1"
    text = "# Existing asset discovery\n\n"
    text += f"Source: {root}. Read-only walk; {len(rows)} candidate assets. Dataset images, vendor trees, caches, weights and backup/offload trees excluded.\n\n"
    text += "\n".join(
        f"- `{x['path']}`: {x['shape']}, {x['dtype']}, range [{x['minimum']}, {x['maximum']}], NaN {x['nan_count']}"
        for x in arrays
    )
    text += "\n\nKnown candidate notebook_results_real root: " + str(
        (root / "notebook_results_real").exists()
    )
    text += "\nLegacy Windows implementation is preserved under legacy/windows_snapshot. CSV inventory includes brightness, pairing, bbox, crop and manifests. PNGs are visualization only.\n"
    output("reports/EXISTING_ASSET_DISCOVERY.md").write_text(text)
    audit = f"""# Heatmap source audit

Primary reusable evidence: `{heat}`.
Numerical arrays occupancy_known.npy, occupancy_positive.npy, presence_count.npy,
observation_count.npy; schema presence-v2, 64×64 grids by category/defect/view.
Generation: `{root}/mv_analysis/presence_heatmaps.py`; original coarse_occupancy via
`{root}/mv_analysis/legacy_bridge.py` and legacy/windows_snapshot coursework.
Split: prior windows-project Train NG ONLY, not the requested Benchmark30K split.
Coordinates: full image x/width,y/height; no crop or ROI registration.
occupancy_known = presence_count / n_known; occupancy_positive = presence_count / n_positive.
These are frequencies, not HCGAN count arrays. observation_count is a spatially constant
provided-mask count, not verified surface exposure. n_unknown excludes missing masks.
Known=0 is NaN. Empty provided masks count as known. No verified ROI or physical alignment.
Groups and denominators are in heatmap_groups.json and heatmap_summary.csv.
Reproduction possible with existing source metadata, policy and dataset; not rerun globally here.

Other spatial_*/occupancy_known.npy assets follow area-v1: inspect run metadata before use.
Model HVQ anomaly scores, RT-DETR boxes and GUI approximate surface projections are
separate categories. None is accepted as GT evidence. PNG colors are never inverted to counts.
See inventory for array dimensions/ranges and exact absolute paths.
"""
    output("reports/HEATMAP_SOURCE_AUDIT.md").write_text(audit)
    common = [r["path"] for r in rows if Path(r["path"]).name == "master_manifest.csv"]
    dump(
        "reports/discovery.json",
        {
            "root": str(root),
            "candidates": len(rows),
            "numeric_arrays": len(arrays),
            "common_master_manifests": common,
            "taxonomy_found": DEFAULT_TAXONOMY.exists(),
            "excluded": sorted(PRUNE),
            "scope": "MV plus shallow home project-name inspection; no private agent project traversal",
        },
    )
    return {"candidates": len(rows), "numeric_arrays": len(arrays), "common_manifests": common}


def audit_data(data_root):
    root = Path(data_root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset root missing: {root}")
    d = table(DEFAULT_METADATA)
    cats = sorted(p.name for p in root.iterdir() if p.is_dir())
    report = {
        "source": str(DEFAULT_METADATA),
        "source_sha256": sha(DEFAULT_METADATA),
        "metadata_images": len(d),
        "categories": cats,
        "products": d.product_id.nunique(),
        "split_counts": d.split.value_counts().to_dict(),
        "image_formats": ["jpg"],
        "mask_formats": ["png"],
        "provided_masks": int(d.mask_path.ne("").sum()),
        "missing_ng_masks": int((d.status.eq("NG") & d.mask_path.eq("")).sum()),
        "resolutions": d.groupby(["width", "height"])
        .size()
        .rename("images")
        .reset_index()
        .to_dict("records"),
        "taxonomy_source": str(DEFAULT_TAXONOMY),
        "taxonomy_sha256": sha(DEFAULT_TAXONOMY),
        "class_count": len(json.loads(DEFAULT_TAXONOMY.read_text())["name_to_id"]),
        "limitation": "Existing validated metadata analyzed; all image bytes not decoded again",
    }
    dump("reports/dataset_audit.json", report)
    output("reports/DATASET_SOURCE_AUDIT.md").write_text(
        "# Dataset source audit\n\n"
        + json.dumps(report, indent=2)
        + "\n\nProduct = category/status[/defect]/Sserial directory. C1–C5 from filename `_C[1-5]_`. Same stem .jpg/.png pairing. 0..255 grayscale support uses reviewed >0 policy, not pixel class IDs; defect semantics from conflict-resolved metadata. Preserve source PNG. Semantic masks require explicit value-to-class mapping.\n"
    )
    output("reports/ROI_SOURCE_AUDIT.md").write_text("""# ROI source audit

Existing MV outputs/adaptive_crop_full_v1/final_crop_manifest.csv and
outputs/adaptive_crop_applied_20261117_v1 contain crop decisions; generation code
mv_analysis/crop_manifest.py, object_aware_crop.py, scripts/generate_full_crop_manifest.py.
XYXY_EXCLUSIVE_ORIGINAL_PIXELS is documented by the existing adapter.
A crop rectangle is not a surface mask. HCGAN currently uses border-Lab-distance,
Otsu + largest component as an independent PROPOSED surface mask; all require review.
No 30-category physical allowed/forbidden rules have been asserted.
Common 448 preprocessing and GAN patches use explicit crop/resize contracts; no physical
multiview correspondence or 3D GUI geometry is inferred.
""")
    return report
