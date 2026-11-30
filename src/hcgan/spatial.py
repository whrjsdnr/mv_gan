import json

"""GT occupancy counts with UNKNOWN and support-aware location policies."""

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, distance_transform_edt

from .common import ROOT, dump, output
from .data import source, state, table
from .geometry import coarse, decode_mask, read, roi_candidate

POLICIES = ["random", "frequency", "rare", "unseen", "boundary", "hybrid"]


def accumulate(observations, size=64, min_known=5):
    positive = np.zeros((size, size), np.int32)
    known = np.zeros_like(positive)
    unknown = np.zeros_like(positive)
    surface = np.zeros_like(positive)
    for mask, roi in observations:
        r = cv2.resize(roi.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST) > 0
        surface += r
        if mask is None:
            unknown += r
        else:
            known += r
            positive += coarse(mask, size) & r
    h = np.full((size, size), np.nan, np.float32)
    np.divide(positive, known, out=h, where=known > 0)
    conf = np.minimum(known / min_known, 1).astype(np.float32)
    roi = surface > 0
    return {
        "occupancy_positive": positive,
        "occupancy_known": known,
        "occupancy_unknown": unknown,
        "defect_probability": h,
        "confidence_map": conf,
        "roi_mask": roi,
        "rare_region_map": np.where(known > 0, roi * conf * (1 - np.nan_to_num(h)) ** 2, 0),
        "unseen_region_map": (known >= min_known) & (positive == 0) & roi,
    }


def build_heatmaps():
    s = state()
    d = table(ROOT / "manifests/source.csv")
    d = d[d.split.eq("train")]
    coverage = []
    groups = []
    for (category, view), group in d.groupby(["category", "view"]):
        groups.append((category, view, None, group))
        for cid in sorted(group.loc[group.status.eq("NG"), "class_id"].unique()):
            groups.append((category, view, int(cid), group))
    for category, view, class_id, group in groups:

        def observations(group=group, class_id=class_id):
            for r in group.to_dict("records"):
                image = read(source(s["data_root"], r["image_path"]))
                roi = roi_candidate(image)
                mask = None
                if r["mask_path"]:
                    mask = decode_mask(read(source(s["data_root"], r["mask_path"]), True))
                elif r["status"] == "OK" and r["normal_label_trusted"]:
                    mask = np.zeros(roi.shape, bool)
                if mask is not None and class_id is not None and r["class_id"] != class_id:
                    mask = np.zeros_like(mask)
                yield mask, roi

        folder = f"artifacts/heatmaps/{category}/{view}" + (
            f"/class_{class_id}" if class_id is not None else ""
        )
        from .common import digest

        fingerprint = digest([group.to_csv(index=False), class_id, "gt-presence-surface-v1"])
        marker = ROOT / f"{folder}/state.json"
        if marker.exists() and json.loads(marker.read_text()).get("fingerprint") == fingerprint:
            with np.load(ROOT / f"{folder}/maps.npz") as z:
                maps = dict(z)
        else:
            maps = accumulate(observations())
        np.savez_compressed(output(f"{folder}/maps.npz"), **maps)
        dump(
            f"{folder}/state.json",
            {"fingerprint": fingerprint, "scope": s["scope"], "class_id": class_id},
        )
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 4, figsize=(14, 3))
        for ax, key in zip(
            axes, ["defect_probability", "confidence_map", "rare_region_map", "unseen_region_map"]
        ):
            ax.imshow(maps[key], vmin=0, vmax=1)
            ax.set_title(key)
        fig.suptitle(s["scope"] + " GT; FULL_IMAGE_NORMALIZED; ROI REVIEW_REQUIRED")
        fig.tight_layout()
        fig.savefig(output(f"{folder}/overview.png"))
        plt.close(fig)
        coverage.append(
            {
                "class_id": class_id,
                "category": category,
                "view": view,
                "images": len(group),
                "scope": s["scope"],
                "known_cells": int((maps["occupancy_known"] > 0).sum()),
                "unseen_cells": int(maps["unseen_region_map"].sum()),
                "coordinate": "FULL_IMAGE_NORMALIZED",
                "roi_status": "REVIEW_REQUIRED",
                "path": f"{folder}/maps.npz",
            }
        )
    output("artifacts/heatmaps/heatmap_manifest.csv").write_text(
        pd.DataFrame(coverage).to_csv(index=False)
    )
    output("reports/heatmap_coverage.csv").write_text(pd.DataFrame(coverage).to_csv(index=False))
    dump(
        "reports/heatmap_build.json",
        {
            "groups": len(coverage),
            "scope": s["scope"],
            "split": "train ONLY, internal_validation excluded",
            "grid": 64,
            "min_known": 5,
            "count_semantics": "positive=presence count; known=trusted label and candidate surface count",
            "alignment": "Unregistered normalized original coordinates; manual review required",
        },
    )
    return coverage


def weights(maps, policy, allowed=None, min_known=5, gamma=2):
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy: {policy}")
    roi = maps["roi_mask"].astype(bool)
    valid = roi & (maps["occupancy_known"] > 0)
    if allowed is not None:
        valid &= allowed.astype(bool)
    h = np.nan_to_num(maps["defect_probability"])
    confidence = maps["confidence_map"]
    if policy == "hybrid":
        parts = [weights(maps, p, allowed, min_known, gamma) for p in POLICIES[:-1]]
        return sum(p / p.sum() for p in parts if p.sum() > 0) / max(
            1, sum(p.sum() > 0 for p in parts)
        )
    if policy == "random":
        w = np.ones_like(h)
    elif policy == "frequency":
        w = h
    elif policy == "rare":
        w = confidence * (1 - h) ** gamma
    elif policy == "unseen":
        w = (maps["occupancy_known"] >= min_known) & (maps["occupancy_positive"] == 0)
    else:
        w = distance_transform_edt(roi) <= 2
    return w * valid


def sample(maps, policy, footprint=None, allowed=None, seed=42, count=1):
    w = weights(maps, policy, allowed).astype(float)
    if footprint is not None:
        # scipy erosion anchor=floor(shape/2), including asymmetric/even masks.
        support = maps["roi_mask"].astype(bool) & (maps["occupancy_known"] > 0)
        if allowed is not None:
            support &= allowed.astype(bool)
        fits = binary_erosion(support, structure=footprint.astype(bool), border_value=0)
        w *= fits
    if not np.isfinite(w).all() or w.sum() <= 0:
        raise ValueError(f"No valid full-mask placement for policy {policy}")
    rng = np.random.default_rng(seed)
    index = rng.choice(w.size, size=count, p=w.ravel() / w.sum())
    return np.column_stack(np.unravel_index(index, w.shape))[:, ::-1]


def preview(category, view):
    path = ROOT / f"artifacts/heatmaps/{category}/{view}/maps.npz"
    if not path.exists():
        raise ValueError(
            "Heatmap unavailable for category/view; build matching train heatmaps first"
        )
    with np.load(path) as z:
        maps = dict(z)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 7, figsize=(21, 3))
    axes[0].imshow(maps["defect_probability"])
    axes[0].set_title("GT frequency")
    for ax, p in zip(axes[1:], POLICIES):
        ax.imshow(maps["roi_mask"], cmap="gray")
        try:
            xy = sample(maps, p, footprint=np.ones((3, 3)), count=200)
            ax.scatter(xy[:, 0], xy[:, 1], s=2)
        except ValueError:
            ax.text(3, 30, "NO VALID REGION", fontsize=8)
        ax.set_title(p)
    fig.suptitle("DEV_ONLY location samples; no GAN images")
    fig.tight_layout()
    p = output(f"artifacts/previews/{category}_{view}_sampling.png")
    fig.savefig(p)
    plt.close(fig)
    return str(p)


# 기존 단일 시점 로직을 보존하면서 개발자 A의 spatial 하위 모듈을 연결합니다.
from pathlib import Path as _NamespacePath

__path__ = [str(_NamespacePath(__file__).with_suffix(""))]
