"""GT를 제품 ROI에 합치지 않는 ROI 감사와 Stage 2 전용 위치 통계 재구축 CLI입니다."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from hcgan.common import digest, dump, guard, output, setup, sha
from hcgan.data import source
from hcgan.geometry import coarse, decode_mask, read, roi_candidate

from .data import SpatialDataset
from .preprocess import transform
from .regions import ROI_VERSION, product_regions, valid_learning_region


def nearest_crop(mask, crop, size=448):
    """마스크를 기존 Torch nearest와 같은 floor 인덱스로 변환합니다. RGB에는 쓰지 않습니다."""
    x0, y0, x1, y1 = crop
    ys = (np.arange(size) * (y1 - y0) / size).astype(int) + y0
    xs = (np.arange(size) * (x1 - x0) / size).astype(int) + x0
    return mask[ys[:, None], xs[None, :]]


def audited_frames(data):
    """원본 RGB/GT를 한 장씩 읽습니다. 제품 ROI 함수에 GT를 전달하지 않습니다."""
    for product in data.products:
        for r in data.rows(product["product_id"]):
            guard()
            rgb = read(source(data.state["data_root"], r["image_path"]))
            raw = (
                decode_mask(read(source(data.state["data_root"], r["mask_path"]), True))
                if r["mask_path"]
                else None
            )
            known = raw is not None or r["status"] == "OK"
            if raw is None and known:
                raw = np.zeros(rgb.shape[:2], bool)
            legacy = roi_candidate(rgb)
            regions = product_regions(rgb)
            crop = [r[k] for k in ("x0", "y0", "x1", "y1")]
            image, mask, old, flags = transform(rgb, raw, legacy, crop)
            valid = (
                known
                and not flags["mask_erased"]
                and not (raw is not None and raw.any() and not mask.any())
            )
            yield (
                r,
                rgb,
                raw,
                known,
                image[0].permute(1, 2, 0).numpy(),
                mask[0, 0].numpy(),
                old[0, 0].numpy(),
                regions,
                crop,
                flags,
                valid,
            )


def audit(prepared, folder):
    """동일 crop/GT에 대해 전후 ROI와 제외된 GT를 비교합니다. 평가 영역은 전부 유지합니다."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    panels = {}
    for split in ("train", "internal_validation"):
        data = SpatialDataset(prepared, split)
        for r, rgb, raw, known, image, mask, old, regions, crop, flags, valid in audited_frames(
            data
        ):
            new = nearest_crop(regions["product_roi"], crop)
            learning = valid_learning_region(mask, valid)
            ratio = float(mask.mean())
            size = (
                "empty"
                if not mask.any()
                else ("small" if ratio < 0.001 else "medium" if ratio < 0.01 else "large")
            )
            key = digest(r["image_path"])[:16]
            np.savez_compressed(
                folder / f"{key}_regions.npz",
                product_roi=new,
                valid_learning_region=learning,
                generation_roi=nearest_crop(regions["generation_roi"], crop),
                generation_candidate=nearest_crop(regions["generation_candidate"], crop),
                uncertain_interior=nearest_crop(regions["uncertain_interior"], crop),
            )
            rows.append(
                {
                    "product_id": r["product_id"],
                    "category": r["category"],
                    "view": r["view"],
                    "split": split,
                    "mask_known": valid,
                    "gt_pixels": int(mask.sum()),
                    "outside_before": int((mask & ~old).sum()),
                    "outside_after": int((mask & ~new).sum()),
                    "training_excluded_gt": int((mask & ~learning).sum()) if valid else None,
                    "known_training_pixels": int(learning.sum()),
                    "defect_size_bin": size,
                    "before_roi_area": int(old.sum()),
                    "after_roi_area": int(new.sum()),
                    "product_roi_status": regions["status"],
                    "generation_allowed_pixels": 0,
                    "regions_file": f"{key}_regions.npz",
                    "crop_policy": r["crop_policy"],
                    "transform": flags,
                }
            )
            old_overlay = image.copy()
            old_overlay[mask & ~old] = [1, 0, 0]
            new_overlay = image.copy()
            new_overlay[mask & ~new] = [1, 0, 0]
            panels.setdefault(r["product_id"], []).append(
                (r["view"], valid, [image, mask, old, new, old_overlay, new_overlay])
            )
    for i, (pid, views) in enumerate(panels.items()):
        fig, axes = plt.subplots(6, 5, figsize=(14, 16))
        for j, (view, valid, values) in enumerate(views):
            for k, v in enumerate(values):
                axes[k, j].imshow(v, cmap="gray")
                axes[k, j].axis("off")
                if j == 0:
                    axes[k, j].set_ylabel(
                        [
                            "RGB",
                            "GT",
                            "Before ROI",
                            "New silhouette",
                            "Excluded GT before",
                            "Excluded GT after",
                        ][k]
                    )
            axes[0, j].set_title(view + (" known" if valid else " UNKNOWN"))
        fig.suptitle(pid + " | red = GT outside candidate | generation blocked pending review")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(folder / f"roi_product_{i:02}.png", dpi=90)
        plt.close(fig)
    summary = {
        "roi_version": ROI_VERSION,
        "source_state": sha(Path(prepared) / "state.json"),
        "scope": data.state["scope"],
        "rows": rows,
        "total_products": len(panels),
        "gt_merged_into_roi": False,
        "learning_region_policy": "ALL_RELIABLY_LABELLED_PIXELS",
        "generation_policy": "NO_APPROVED_SURFACE_NO_GENERATION",
    }
    dump(folder / "audit_private.json", summary)
    with (folder / "roi_metrics.csv").open("w") as f:
        keys = [k for k in rows[0] if k != "transform"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return summary


def rebuild(prepared, folder, min_known=5):
    """Train GT를 ROI로 자르지 않은 이미지 평면 통계를 만듭니다. 물리 표면 통계로 오해하면 안 됩니다."""
    data = SpatialDataset(prepared, "train")
    acc = {}
    ids = []
    for r, rgb, raw, known, image, mask, old, regions, crop, flags, valid in audited_frames(data):
        key = (r["category"], r["view"])
        a = acc.setdefault(
            key,
            {
                k: np.zeros((64, 64), np.int32)
                for k in ("positive", "known", "unknown", "roi_support")
            },
        )
        a["roi_support"] += cv2.resize(
            regions["product_roi"].astype(np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST
        )
        if known:
            a["known"] += 1
            if raw is not None:
                a["positive"] += coarse(raw, 64)
        else:
            a["unknown"] += 1
        ids.append(r["product_id"])
    records = []
    old_false_total = remaining = 0
    for (category, view), a in sorted(acc.items()):
        known = a["known"]
        pos = a["positive"]
        total = known + a["unknown"]
        h = np.full((64, 64), np.nan, np.float32)
        np.divide(pos, known, out=h, where=known > 0)
        sufficient = known >= min_known
        frequent = sufficient & (pos > 0) & (h >= 0.2)
        rare = sufficient & (pos > 0) & (h < 0.2)
        clean = sufficient & (pos == 0)
        insufficient = ~sufficient
        product = a["roi_support"] >= np.maximum(1, total * 0.5)
        confidence = np.minimum(known / min_known, 1).astype(np.float32)
        # 이미지 평면의 '관측 불량 없음'과 '검수된 표면에서 생성 가능'은 다릅니다.
        generation = np.zeros((64, 64), bool)
        unseen = clean & product & generation
        oldpath = Path(prepared) / f"heatmaps/{category}/{view}.npz"
        old_false = 0
        if oldpath.exists():
            with np.load(oldpath) as z:
                old_wrong = (pos > 0) & (z["positive"] == 0) & (z["known"] >= min_known)
                old_false = int(old_wrong.sum())
                remaining += int((old_wrong & unseen).sum())
        out = folder / category / view
        out.mkdir(parents=True)
        np.savez_compressed(
            out / "prior.npz",
            occupancy_positive=pos,
            occupancy_known=known,
            occupancy_unknown=a["unknown"],
            defect_probability=h,
            confidence_map=confidence,
            roi_mask=product,
            rare_region_map=np.where(rare, confidence * (1 - np.nan_to_num(h)) ** 2, 0),
            unseen_region_map=unseen,
            observed_no_defect_map=clean,
            observed_frequent_map=frequent,
            observed_rare_map=rare,
            insufficient_observation_map=insufficient,
            generation_allowed_mask=generation,
            product_roi_support=a["roi_support"],
        )
        records.append(
            {
                "category": category,
                "view": view,
                "path": str((out / "prior.npz").relative_to(folder)),
                "sha256": sha(out / "prior.npz"),
                "old_false_unseen_cells": old_false,
                "observed_clean_cells": int(clean.sum()),
                "unseen_generatable_cells": 0,
            }
        )
        old_false_total += old_false
    report = {
        "version": "image-plane-gt-prior-v2",
        "stage": "STAGE2_ONLY",
        "scope": data.state["scope"],
        "coordinate": "ORIGINAL_FULL_IMAGE_64_NOT_PHYSICAL_SURFACE",
        "known_definition": "FULL_IMAGE_RELIABLY_LABELLED",
        "product_ids": sorted(set(ids)),
        "product_hash": digest(sorted(set(ids))),
        "source_manifest_hash": data.state["manifest_hash"],
        "taxonomy_hash": data.state["taxonomy_sha256"],
        "crop_hash": data.state["crop_sha256"],
        "roi_version": ROI_VERSION,
        "groups": records,
        "old_false_unseen_cells": old_false_total,
        "remaining_old_false_unseen_cells": remaining,
        "generation_status": "BLOCKED_PENDING_INDEPENDENT_SURFACE_REVIEW",
        "min_known": min_known,
    }
    dump(folder / "prior_manifest.json", report)
    return report


def stage2_channels(path, require_generation=True):
    """공통5채널 순서를 유지합니다. 검수된 생성 영역이 없으면 생성 요청을 명시적으로 차단합니다."""
    with np.load(path) as z:
        if require_generation and not z["generation_allowed_mask"].any():
            raise ValueError(
                "검수된 Generation ROI가 없습니다. 이미지 평면의 clean map은 생성 허가가 아닙니다."
            )
        return np.stack(
            [
                np.nan_to_num(z[k])
                for k in (
                    "defect_probability",
                    "confidence_map",
                    "rare_region_map",
                    "unseen_region_map",
                    "roi_mask",
                )
            ]
        )


def main():
    """기존 결과를 덮지 않는 독립 CLI입니다."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["audit", "rebuild-prior"])
    p.add_argument("--prepared", default="artifacts/spatial/scn/fixture_448_v2")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    setup(42, 2)
    folder = output(a.output)
    if folder.exists():
        p.error("기존 결과를 덮지 않습니다. 새 경로를 지정하세요.")
    folder.mkdir()
    (audit if a.action == "audit" else rebuild)(a.prepared, folder)


if __name__ == "__main__":
    main()
