"""Read-only source adapters; local derived manifests and lazy unpaired patches."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .common import ROOT, digest, dump, output, sha
from .geometry import (
    bbox,
    crop_resize,
    decode_mask,
    instances,
    patch_box,
    read,
    roi_candidate,
)

DEFAULT_ROOT = Path.home() / "MV/dataset"
DEFAULT_METADATA = (
    Path.home() / "MV/outputs/filename_class_resolution_v1/image_metadata_with_split.csv"
)
DEFAULT_TAXONOMY = Path.home() / "MV/inference/classes_141.json"


def source(root, relative):
    root = Path(root).expanduser().resolve()
    p = (root / relative).resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise ValueError(f"Missing source file or unsafe path: {relative}")
    return p


def table(path):
    return pd.read_csv(path, keep_default_na=False)


def validate_split(d):
    if d.image_path.duplicated().any():
        raise ValueError("Duplicate image paths")
    if d.groupby("product_id").split.nunique().gt(1).any():
        raise ValueError("Product leakage across splits")
    if not d.view.isin(["C1", "C2", "C3", "C4", "C5"]).all():
        raise ValueError("Invalid view")


def validate_patch_split(rows, sources):
    lookup = sources.set_index("image_path").to_dict("index")
    for r in rows:
        for key, product, status in [
            ("normal_image", "normal_product_id", "OK"),
            ("defect_image", "defect_product_id", "NG"),
        ]:
            p = r[key]
            if p not in lookup:
                raise ValueError("Patch references unknown source image")
            ref = lookup[p]
            if (
                ref["split"] != "train"
                or ref["product_id"] != r[product]
                or ref["status"] != status
            ):
                raise ValueError("Patch product split or label leakage")
            if ref["category"] != r["category"] or ref["view"] != r["view"]:
                raise ValueError("Unmatched patch category/view")
        ref = lookup[r["defect_image"]]
        if int(ref["class_id"]) != int(r["class_id"]) or ref["mask_path"] != r["mask_path"]:
            raise ValueError("Patch class/mask mapping mismatch")
        box = np.asarray(json.loads(r["crop"]), float)
        if (
            box.shape != (4,)
            or not np.isfinite(box).all()
            or (box != np.floor(box)).any()
            or (box[:2] < 0).any()
            or (box[2:] <= box[:2]).any()
        ):
            raise ValueError("Invalid patch crop geometry")
        if "width" in ref and "height" in ref and (box[2] > ref["width"] or box[3] > ref["height"]):
            raise ValueError("Patch crop exceeds source dimensions")


def prepare(
    data_root=DEFAULT_ROOT,
    metadata=DEFAULT_METADATA,
    common_manifest=None,
    taxonomy=DEFAULT_TAXONOMY,
    category="toothbrush",
    view="C1",
    per_status=64,
):
    data_root = Path(data_root).expanduser().resolve()
    metadata = Path(common_manifest or metadata).expanduser()
    d = table(metadata)
    required = {
        "image_path",
        "mask_path",
        "product_id",
        "category",
        "view",
        "status",
        "defect_type",
        "split",
    }
    if required - set(d):
        raise ValueError(f"Manifest missing columns: {sorted(required - set(d))}")
    validate_split(d)
    if common_manifest:
        expected = {"train": 21000, "validation": 4500, "test": 4500}
        if (
            len(d) != 30000
            or d.category.nunique() != 30
            or d.product_id.nunique() != 6000
            or d.split.value_counts().to_dict() != expected
        ):
            raise ValueError(
                "Common Benchmark30K contract mismatch: expected 30,000 images, 6,000 products, 30 categories, 21k/4.5k/4.5k"
            )
        groups = d.groupby("product_id").agg(n=("view", "size"), v=("view", "nunique"))
        if not (groups.n.eq(5) & groups.v.eq(5)).all():
            raise ValueError("Common manifest requires complete five-view products")
    mapping = json.loads(Path(taxonomy).read_text())["name_to_id"]
    if len(mapping) != 141 or set(mapping.values()) != set(range(141)):
        raise ValueError("Expected unchanged 141-class mapping")
    # Never ingest common validation/test; internal validation is carved out of train.
    d = d[d.split.eq("train")].copy()
    scope = "COMMON_TRAIN" if common_manifest else "DEV_ONLY"
    if not common_manifest:
        d = d[d.category.eq(category) & d.view.eq(view)]
        selected = []
        for status in ["OK", "NG"]:
            group = d[d.status.eq(status)]
            if status == "NG":
                group = group[group.mask_path.ne("")]
            ids = sorted(group.product_id.unique(), key=lambda x: digest(x))[: per_status + 16]
            selected.append(group[group.product_id.isin(ids)])
        d = pd.concat(selected).copy()
    ids = sorted(d.product_id.unique(), key=lambda x: digest(x))
    valid = {p for p in ids if int(digest(p)[:8], 16) % 5 == 0}
    d["source_split"] = "train"
    d["split"] = np.where(d.product_id.isin(valid), "internal_validation", "train")
    d["scope"] = scope
    d["image_id"] = d.image_path.map(lambda x: digest(x)[:16])
    d["class_id"] = [mapping[f"{c}/{t}"] for c, t in zip(d.category, d.defect_type)]
    d["normal_label_trusted"] = d.status.eq("OK")
    validate_split(d)
    for r in d.to_dict("records"):
        source(data_root, r["image_path"])
        if r["mask_path"]:
            source(data_root, r["mask_path"])
    output("manifests/source.csv").write_text(d.to_csv(index=False))
    for name, part in [
        ("gan_normal_train", d[d.split.eq("train") & d.status.eq("OK")]),
        ("gan_defect_train", d[d.split.eq("train") & d.status.eq("NG")]),
        ("gan_validation", d[d.split.eq("internal_validation")]),
    ]:
        output(f"manifests/{name}.csv").write_text(part.to_csv(index=False))
    dump("manifests/taxonomy.json", {"name_to_id": mapping})
    state = {
        "scope": scope,
        "benchmark_status": "AVAILABLE" if common_manifest else "BLOCKED_BY_MANIFEST",
        "data_root": str(data_root),
        "metadata": str(metadata),
        "source_sha256": sha(metadata),
        "taxonomy_source": str(taxonomy),
        "taxonomy_sha256": sha(taxonomy),
        "selected_images": len(d),
        "selected_products": d.product_id.nunique(),
        "split_counts": d.split.value_counts().to_dict(),
        "seed": 42,
    }
    dump("manifests/state.json", state)
    dump(
        "reports/data_leakage.json",
        {"product_overlap": 0, "source_splits": ["train"], "scope": scope},
    )
    return state


def state():
    p = ROOT / "manifests/state.json"
    if not p.exists():
        raise ValueError("Run hcgan prepare-data first; source data/manifest required")
    return json.loads(p.read_text())


def analyze():
    s = state()
    d = table(ROOT / "manifests/source.csv")
    rows, rois, patches, failures = [], [], [], []
    eligibility = {}
    normals = d[d.status.eq("OK") & d.split.eq("train")]
    # Cache only packed ROI masks (bounded to 64 references, ~8 MiB), never source RGB images.
    normal_roi = {}
    for n in normals.head(64).to_dict("records"):
        im = read(source(s["data_root"], n["image_path"]))
        try:
            nr = roi_candidate(im)
        except ValueError:
            continue
        normal_roi[n["image_path"]] = (nr.shape, np.packbits(nr))
    # Sequential source decoding; packed ROI cache is separate from source pixels.
    for r in d[d.status.eq("NG") & d.mask_path.ne("")].to_dict("records"):
        mask = decode_mask(read(source(s["data_root"], r["mask_path"]), True))
        im = read(source(s["data_root"], r["image_path"]))
        if mask.shape != im.shape[:2]:
            raise ValueError("Image/mask geometry mismatch")
        roi = roi_candidate(im)
        rois.append(
            {
                "image_id": r["image_id"],
                "roi_bbox": json.dumps(bbox(roi)),
                "roi_fraction": float(roi.mean()),
                "status": "REVIEW_REQUIRED",
            }
        )
        for i, inst in enumerate(instances(mask)):
            inst.update(
                instance_id=f"{r['image_id']}-{i}",
                image_id=r["image_id"],
                product_id=r["product_id"],
                category=r["category"],
                view=r["view"],
                class_id=r["class_id"],
                roi_relative_area=inst["mask_area"] / max(roi.sum(), 1),
            )
            rows.append(inst)
        if r["split"] != "train" or not mask.any():
            continue
        # Focus on one connected component; all mask support within crop is retained.
        comps = instances(mask)
        inst = max(comps, key=lambda x: x["mask_area"])
        x0, y0, x1, y1 = inst["bbox"]
        extent = min(max(128, 2 * max(x1 - x0, y1 - y0)), min(mask.shape))
        box = patch_box(inst["centroid"], extent, mask.shape)
        compatible = normals[normals.category.eq(r["category"]) & normals.view.eq(r["view"])]
        if not len(compatible):
            failures.append({"image_id": r["image_id"], "reason": "NO_MATCHED_NORMAL"})
            continue
        accepted = False
        accepted_count = 0
        for n in compatible.to_dict("records"):
            if n["image_path"] not in normal_roi:
                continue
            shape, packed = normal_roi[n["image_path"]]
            if shape != im.shape[:2]:
                continue
            nr = np.unpackbits(packed, count=int(np.prod(shape))).reshape(shape).astype(bool)
            target = crop_resize(mask, box, 64, True) > 0
            allowed = crop_resize(nr, box, 64, True) > 0
            if (target & ~allowed).any() or not target.any():
                continue
            patches.append(
                {
                    "patch_id": digest([r["image_id"], n["image_id"]])[:16],
                    "normal_image": n["image_path"],
                    "normal_id": n["image_id"],
                    "normal_product_id": n["product_id"],
                    "defect_image": r["image_path"],
                    "defect_product_id": r["product_id"],
                    "mask_path": r["mask_path"],
                    "crop": json.dumps(box),
                    "category": r["category"],
                    "view": r["view"],
                    "class_id": r["class_id"],
                    "split": "train",
                    "scope": s["scope"],
                }
            )
            from .geometry import valid_patch_sizes

            eligibility[patches[-1]["patch_id"]] = valid_patch_sizes(mask, nr, box)
            accepted = True
            accepted_count += 1
            if accepted_count >= 10:
                break
        if not accepted:
            failures.append({"image_id": r["image_id"], "reason": "NO_ROI_COMPATIBLE_NORMAL"})
    for name, data in [
        ("gan_defect_instances", rows),
        ("gan_roi_manifest", rois),
        ("gan_patch_manifest", patches),
    ]:
        output(f"manifests/{name}.csv").write_text(pd.DataFrame(data).to_csv(index=False))
    dump("manifests/patch_size_eligibility.json", eligibility)
    dump(
        "reports/patch_preparation.json",
        {
            "instances": len(rows),
            "patch_pairs": len(patches),
            "normal_patch_references": len(patches),
            "real_defect_patches": len(patches),
            "unique_normal_products": len({x["normal_product_id"] for x in patches}),
            "unique_defect_products": len({x["defect_product_id"] for x in patches}),
            "failures": failures,
        },
    )
    dump(
        "manifests/gan_manifest_sha256.json",
        {p.name: sha(p) for p in (ROOT / "manifests").glob("*.csv")},
    )
    if not patches:
        raise ValueError("No ROI-compatible real patches; inspect reports/patch_preparation.json")
    return {"instances": len(rows), "patch_pairs": len(patches), "failures": len(failures)}


class PatchDataset(Dataset):
    def __init__(self, size=64):
        self.state = state()
        self.rows = table(ROOT / "manifests/gan_patch_manifest.csv").to_dict("records")
        validate_patch_split(self.rows, table(ROOT / "manifests/source.csv"))
        self.excluded_for_size = 0
        eligible_path = ROOT / "manifests/patch_size_eligibility.json"
        if eligible_path.exists():
            eligibility = json.loads(eligible_path.read_text())
            original_count = len(self.rows)
            self.rows = [r for r in self.rows if size in eligibility.get(r["patch_id"], [])]
            self.excluded_for_size = original_count - len(self.rows)
        elif size != 64:
            raise ValueError("Missing resolution eligibility audit; rerun analyze-morphology")
        if not self.rows:
            raise ValueError("No patches; run analyze-morphology")
        self.size = size
        self.categories = sorted(
            json.loads((ROOT / "manifests/taxonomy.json").read_text())["name_to_id"]
        )
        self.category_names = sorted({x.split("/")[0] for x in self.categories})

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        box = json.loads(r["crop"])
        root = self.state["data_root"]
        normal = read(source(root, r["normal_image"]))
        real = read(source(root, r["defect_image"]))
        mask = decode_mask(read(source(root, r["mask_path"]), True))
        roi = roi_candidate(normal)
        m = crop_resize(mask, box, self.size, True) > 0
        allowed = crop_resize(roi, box, self.size, True) > 0
        if not m.any() or (m & ~allowed).any():
            raise ValueError("Patch mask vanished or exceeds candidate ROI")
        hp = ROOT / f"artifacts/heatmaps/{r['category']}/{r['view']}/maps.npz"
        if not hp.exists():
            raise ValueError("Missing GT heatmap; run build-heatmaps")
        with np.load(hp, allow_pickle=False) as h:
            maps = np.stack(
                [
                    np.nan_to_num(h[k])
                    for k in [
                        "defect_probability",
                        "rare_region_map",
                        "unseen_region_map",
                        "confidence_map",
                        "roi_mask",
                    ]
                ]
            )
        # Full image normalized grid -> original -> exact patch crop -> GAN resolution.
        local = np.stack(
            [
                crop_resize(
                    cv2.resize(
                        a, (normal.shape[1], normal.shape[0]), interpolation=cv2.INTER_NEAREST
                    ),
                    box,
                    self.size,
                    True,
                )
                for a in maps
            ]
        )
        n = crop_resize(normal, box, self.size) / 255
        real = crop_resize(real, box, self.size) / 255
        ids = [
            self.category_names.index(r["category"]),
            int(r["view"][1:]) - 1,
            int(r["class_id"]),
            0,
        ]
        cont = [float(m.mean()), 0.0, 1.0, 0.5]  # area, sin(angle), cos(angle), intensity
        return {
            "normal": torch.tensor(n.transpose(2, 0, 1), dtype=torch.float32),
            "real": torch.tensor(real.transpose(2, 0, 1), dtype=torch.float32),
            "mask": torch.tensor(m[None], dtype=torch.float32),
            "heat": torch.tensor(local, dtype=torch.float32),
            "ids": torch.tensor(ids),
            "continuous": torch.tensor(cont, dtype=torch.float32),
            "index": i,
        }
