"""Automated checks do not establish physical defect realism."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from skimage.metrics import structural_similarity

from .common import ROOT, dump, output, setup, sha
from .data import PatchDataset, source, table
from .geometry import bbox, crop_resize, read, roi_candidate
from .models import Generator
from .spatial import sample
from .training import image_save


def inspect(normal, fake, mask, roi, class_id, mapping, novel=False):
    errors = []
    if normal.shape != fake.shape or fake.ndim != 3 or fake.shape[2] != 3:
        return {"quality_status": "REJECTED", "rejection_reason": "IMAGE_SHAPE"}
    if mask.shape != normal.shape[:2] or roi.shape != mask.shape:
        return {"quality_status": "REJECTED", "rejection_reason": "MASK_SHAPE"}
    if not np.isfinite(fake).all() or not np.isfinite(normal).all():
        errors.append("NONFINITE")
    if np.nanmin(fake) < 0 or np.nanmax(fake) > 1:
        errors.append("PIXEL_RANGE")
    if not mask.any():
        errors.append("EMPTY_MASK")
    if (mask & ~roi).any():
        errors.append("OUTSIDE_ROI")
    if not novel and int(class_id) not in mapping.values():
        errors.append("CLASS_MAPPING")
    delta = np.abs(fake - normal).mean(-1)
    background = ~mask
    mae = float(delta[background].mean()) if background.any() else 0.0
    change = float(delta[mask].mean()) if mask.any() else 0.0
    if mae > 1e-6:
        errors.append("BACKGROUND_CHANGED")
    if change < 1 / 255:
        errors.append("INSUFFICIENT_CHANGE")
    area = float(mask.mean())
    if area < 1 / mask.size or area > 0.5:
        errors.append("SIZE_RANGE")
    # SSIM computed with identical target pixels, then measured over background windows.
    _, ssim_map = structural_similarity(normal, fake, data_range=1.0, channel_axis=2, full=True)
    ssim = float(ssim_map[background].mean()) if background.any() else 1.0
    ring = mask & ~__import__("scipy").ndimage.binary_erosion(mask)
    boundary = float(delta[ring].mean()) if ring.any() else 0.0
    return {
        "quality_status": "REJECTED"
        if errors
        else "NOVEL_EVAL_ONLY"
        if novel
        else "REVIEW_REQUIRED",
        "rejection_reason": ";".join(errors),
        "background_mae": mae,
        "background_ssim": ssim,
        "mean_defect_change": change,
        "area_ratio": area,
        "boundary_change": boundary,
        "physical_realism": "UNVERIFIED",
    }


def generate(
    checkpoint="runs/cpu_tiny/checkpoint.pt",
    policy="rare",
    count=10,
    seed=42,
    destination="artifacts/synthetic",
    novel=False,
):
    if count < 1 or count > 1000:
        raise ValueError("Generation count must be 1..1000 per bounded invocation")
    setup(seed)
    cp = Path(checkpoint)
    if not cp.exists():
        raise ValueError("Trained checkpoint missing; run a real-data training stage first")
    ck = torch.load(cp, map_location="cpu", weights_only=False)
    if ck["global_step"] < 1:
        raise ValueError("Untrained checkpoint cannot be exported as learned GAN output")
    from .common import digest

    if ck["provenance"]["manifest_hash"] != sha(ROOT / "manifests/gan_manifest_sha256.json"):
        raise ValueError("Checkpoint data manifest changed")
    if ck["provenance"]["taxonomy_hash"] != sha(ROOT / "manifests/taxonomy.json"):
        raise ValueError("Checkpoint taxonomy changed")
    config = ck["config"]
    g = Generator(**config["model"])
    g.load_state_dict(ck["generator"])
    g.eval()
    dataset = PatchDataset(config["patch_size"])
    mapping = json.loads((ROOT / "manifests/taxonomy.json").read_text())["name_to_id"]
    rows, qualities, failures, hashes = [], [], [], set()
    sampling_policy = (
        "rare" if policy == "rare_class" else "hybrid" if policy == "novel_morphology" else policy
    )
    novel = novel or policy == "novel_morphology"
    if policy == "rare_class":
        counts = {}
        for r in dataset.rows:
            counts[r["class_id"]] = counts.get(r["class_id"], 0) + 1
        dataset.rows.sort(key=lambda r: counts[r["class_id"]])
    for i in range(count):
        item = dataset[i % len(dataset)]
        ref = dataset.rows[i % len(dataset)]
        normal = item["normal"][None]
        size = normal.shape[-1]
        nfull = read(source(dataset.state["data_root"], ref["normal_image"]))
        roi = crop_resize(roi_candidate(nfull), json.loads(ref["crop"]), size, True) > 0
        with np.load(ROOT / f"artifacts/heatmaps/{ref['category']}/{ref['view']}/maps.npz") as z:
            maps = {
                k: crop_resize(
                    __import__("cv2").resize(
                        z[k].astype(np.float32), (nfull.shape[1], nfull.shape[0]), interpolation=0
                    ),
                    json.loads(ref["crop"]),
                    size,
                    True,
                )
                for k in z.files
            }
        maps["roi_mask"] = maps["roi_mask"].astype(bool) & roi
        mask = item["mask"][0].numpy() > 0
        if novel:
            from .morphology import generate as morph

            footprint = morph("compound", max(8, size // 3), seed + i)
        else:
            x0, y0, x1, y1 = bbox(mask)
            footprint = mask[y0:y1, x0:x1]
            # Bounded shape variation, retaining the original defect class identity provisionally.
            if max(footprint.shape) > size // 2:
                scale = (size // 2) / max(footprint.shape)
                footprint = (
                    __import__("cv2").resize(
                        footprint.astype(np.uint8),
                        (
                            max(1, int(footprint.shape[1] * scale)),
                            max(1, int(footprint.shape[0] * scale)),
                        ),
                        interpolation=0,
                    )
                    > 0
                )
        from .regions import allowed_region

        region_config = yaml.safe_load((ROOT / "configs/regions.yaml").read_text())
        rules = region_config.get("rules", [])
        region_masks = {}
        for rule in rules:
            if rule["category"] == ref["category"] and rule["view"] == ref["view"]:
                if "mask_path" not in rule:
                    raise ValueError("Region rule needs a numerical binary mask_path")
                region = read(ROOT / rule["mask_path"], True) > 0
                region = __import__("cv2").resize(
                    region.astype(np.uint8), (nfull.shape[1], nfull.shape[0]), interpolation=0
                )
                region_masks[rule["region_id"]] = (
                    crop_resize(region, json.loads(ref["crop"]), size, True) > 0
                )
        allowed, _region_status = allowed_region(
            roi,
            region_masks,
            rules,
            ref["category"],
            ref["view"],
            ref["class_id"],
            area=float(footprint.sum() / size**2),
            orientation=0,
            intensity=0.5,
        )
        try:
            x, y = sample(
                maps, sampling_policy, footprint=footprint, allowed=allowed, seed=seed + i
            )[0]
        except ValueError as exc:
            failures.append({"index": i, "reason": str(exc)})
            continue
        target = np.zeros((size, size), bool)
        h, w = footprint.shape
        y0, x0 = y - h // 2, x - w // 2
        target[y0 : y0 + h, x0 : x0 + w] = footprint
        if (target & ~allowed).any():
            raise ValueError("Full placement post-check failed")
        m = torch.tensor(target[None, None], dtype=torch.float32)
        z = torch.randn(1, g.latent)
        cont = item["continuous"][None].clone()
        cont[:, 0] = float(target.mean())
        with torch.no_grad():
            result = g(normal, m, item["heat"][None], item["ids"][None], cont, z)
        n = normal[0].numpy().transpose(1, 2, 0)
        f = result["image"][0].numpy().transpose(1, 2, 0)
        quality = inspect(n, f, target, roi, ref["class_id"], mapping, novel)
        sid = f"{policy}_{seed}_{i:06d}"
        prefix = f"{destination}/{sid}"
        image_path, mask_path = f"{prefix}_image.png", f"{prefix}_mask.png"
        image_save(image_path, result["image"])
        image_save(mask_path, m)
        image_save(f"{prefix}_normal.png", normal)
        change = (result["effective_change"] > 1 / 255).float()
        image_save(f"{prefix}_change.png", change)
        image_save(f"{prefix}_alpha.png", result["alpha"])
        # Compare decoded quantized pixels, not only in-memory float tensors.
        decoded = np.asarray(Image.open(ROOT / image_path)) / 255
        decoded_normal = np.asarray(Image.open(ROOT / f"{prefix}_normal.png")) / 255
        encoded_quality = inspect(
            decoded_normal, decoded, target, roi, ref["class_id"], mapping, novel
        )
        if encoded_quality["quality_status"] == "REJECTED":
            quality = encoded_quality
        from PIL import ImageDraw

        panel = Image.new("RGB", (size * 3, size))
        panel.paste(Image.open(ROOT / f"{prefix}_normal.png"), (0, 0))
        panel.paste(Image.open(ROOT / image_path), (size, 0))
        panel.paste(Image.open(ROOT / mask_path).convert("RGB"), (size * 2, 0))
        b = bbox(target)
        draw = ImageDraw.Draw(panel)
        draw.rectangle([b[0] + size, b[1], b[2] - 1 + size, b[3] - 1], outline="red")
        panel.save(output(f"{prefix}_review.png"))
        checksum = digest(np.round(f, 3).tolist())
        if checksum in hashes:
            quality.update(
                quality_status="REJECTED", rejection_reason="NEAR_DUPLICATE_QUANTIZED_1E-3"
            )
        hashes.add(checksum)
        row = {
            "synthetic_id": sid,
            "source_product_id": ref["normal_product_id"],
            "source_image_id": ref["normal_id"],
            "category": ref["category"],
            "view": ref["view"],
            "generation_policy": policy,
            "defect_type": "NOVEL_COMPOUND"
            if novel
            else next(k for k, v in mapping.items() if v == ref["class_id"]),
            "existing_class_id": "" if novel else ref["class_id"],
            "novel_defect_id": "SYN_COMPOUND" if novel else "",
            "is_novel_defect": novel,
            "region": "PROPOSED_ROI",
            "position_x": int(x),
            "position_y": int(y),
            "area_ratio": float(target.mean()),
            "orientation": 0,
            "intensity": 0.5,
            "image_path": image_path,
            "mask_path": mask_path,
            "normal_path": f"{prefix}_normal.png",
            "roi_reference": ref["normal_image"],
            "crop": ref["crop"],
            "bbox": json.dumps(b),
            "heatmap_version": sha(
                ROOT / f"artifacts/heatmaps/{ref['category']}/{ref['view']}/maps.npz"
            ),
            "generator_version": "HCGAN-0.1",
            "checkpoint_sha256": sha(cp),
            "manifest_sha256": ck["provenance"]["manifest_hash"],
            "seed": seed + i,
            "split": "DEV_ONLY_SYNTHETIC",
            "scope": ck["scope"],
            "quality_status": quality["quality_status"],
            "rejection_reason": quality["rejection_reason"],
            "multiview": "SINGLE_VIEW_ONLY",
            "width": size,
            "height": size,
        }
        dump(f"{prefix}_conditions.json", row)
        rows.append(row)
        qualities.append(dict(synthetic_id=sid, **quality))
    if not rows:
        dump(f"{destination}/generation_failures.json", failures)
        raise ValueError(
            "No valid generation placement; policy has no supported region. See generation_failures.json"
        )
    pd.DataFrame(rows).to_csv(output(f"{destination}/synthetic_manifest.csv"), index=False)
    pd.DataFrame(qualities).to_csv(
        output(f"{destination}/synthetic_quality_report.csv"), index=False
    )
    output(f"{destination}/generation_config.yaml").write_text(
        yaml.safe_dump({"policy": policy, "count": count, "seed": seed, "checkpoint": str(cp)})
    )
    summary = {
        "requested": count,
        "generated": len(rows),
        "placement_failures": failures,
        "trained_steps": ck["global_step"],
        "scope": ck["scope"],
        "approved": 0,
        "physical_realism": "MANUAL_REVIEW_REQUIRED",
    }
    dump(f"{destination}/generation_summary.json", summary)
    return summary


def quality_check(destination="artifacts/synthetic"):
    path = ROOT / f"{destination}/synthetic_manifest.csv"
    if not path.exists():
        raise ValueError("No synthetic manifest; run generate first")
    d = table(path)
    mapping = json.loads((ROOT / "manifests/taxonomy.json").read_text())["name_to_id"]
    qualities = []
    for r in d.to_dict("records"):
        normal = read(ROOT / r["normal_path"]) / 255
        fake = read(ROOT / r["image_path"]) / 255
        mask = read(ROOT / r["mask_path"], True) > 0
        full = read(source(PatchDataset().state["data_root"], r["roi_reference"]))
        roi = crop_resize(roi_candidate(full), json.loads(r["crop"]), fake.shape[0], True) > 0
        q = inspect(
            normal, fake, mask, roi, r["existing_class_id"], mapping, bool(r["is_novel_defect"])
        )
        if r.get("manual_quality_status") == "REJECTED":
            q.update(
                quality_status="REJECTED",
                rejection_reason=r.get("manual_rejection_reason", "MANUAL_REJECTED"),
            )
        qualities.append(dict(synthetic_id=r["synthetic_id"], **q))
        selection = d.synthetic_id.eq(r["synthetic_id"])
        d.loc[selection, "quality_status"] = q["quality_status"]
        d.loc[selection, "rejection_reason"] = q["rejection_reason"]
    d.to_csv(output(f"{destination}/synthetic_manifest.csv"), index=False)
    pd.DataFrame(qualities).to_csv(
        output(f"{destination}/synthetic_quality_report.csv"), index=False
    )
    return {
        "checked": len(qualities),
        "statuses": pd.Series([q["quality_status"] for q in qualities]).value_counts().to_dict(),
    }


def export_dataset(format="coco", destination="artifacts/synthetic", include_review=False):
    p = ROOT / f"{destination}/synthetic_manifest.csv"
    if not p.exists():
        raise ValueError("No generated dataset; run generate first")
    d = table(p)
    mapping = json.loads((ROOT / "manifests/taxonomy.json").read_text())["name_to_id"]
    d = d[
        d.quality_status.isin(["APPROVED", "REVIEW_REQUIRED"] if include_review else ["APPROVED"])
    ]
    d = d[~d.is_novel_defect.astype(bool)]
    images, annotations = [], []
    for i, r in enumerate(d.to_dict("records")):
        x0, y0, x1, y1 = json.loads(r["bbox"])
        cid = int(r["existing_class_id"])
        if cid not in mapping.values():
            raise ValueError("Unknown class ID; export blocked")
        images.append(
            {"id": i, "file_name": r["image_path"], "width": r["width"], "height": r["height"]}
        )
        annotations.append(
            {
                "id": i,
                "image_id": i,
                "category_id": cid,
                "bbox": [x0, y0, x1 - x0, y1 - y0],
                "area": int((read(ROOT / r["mask_path"], True) > 0).sum()),
                "iscrowd": 0,
                "segmentation": {
                    "size": [int(r["height"]), int(r["width"])],
                    "counts": rle(read(ROOT / r["mask_path"], True) > 0),
                },
            }
        )
        if format == "yolo":
            w, h = r["width"], r["height"]
            line = (
                f"{cid} {(x0 + x1) / 2 / w} {(y0 + y1) / 2 / h} {(x1 - x0) / w} {(y1 - y0) / h}\n"
            )
            output(f"{destination}/yolo/labels/{Path(r['image_path']).stem}.txt").write_text(line)
    if format not in ["coco", "yolo"]:
        raise ValueError("Export format must be coco or yolo")
    categories = [{"id": v, "name": k} for k, v in mapping.items()]
    dump(
        f"{destination}/synthetic_annotations.json",
        {"images": images, "annotations": annotations, "categories": categories},
    )
    if format == "yolo":
        output(f"{destination}/yolo/data.yaml").write_text(
            yaml.safe_dump(
                {
                    "names": {v: k for k, v in mapping.items()},
                    "path": "..",
                    "train": "images",
                    "val": None,
                    "validation_status": "EXTERNAL_PRODUCT_DISJOINT_VALIDATION_REQUIRED",
                    "status": "DEV_ONLY_EXPORT_REVIEW",
                }
            )
        )
        import shutil

        for image in images:
            shutil.copyfile(
                ROOT / image["file_name"],
                output(f"{destination}/yolo/images/{Path(image['file_name']).name}"),
            )
    return {
        "format": format,
        "images": len(images),
        "classes": len(mapping),
        "include_review": include_review,
    }


def rle(mask):
    flat = mask.ravel(order="F")
    counts, current, n = [], False, 0
    for value in flat:
        if bool(value) == current:
            n += 1
        else:
            counts.append(n)
            n = 1
            current = bool(value)
    counts.append(n)
    return counts
