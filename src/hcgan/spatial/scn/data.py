"""SQLite 기반 원본 경로·제품 분할·GT prior. RGB는 한 시점씩 지연 로딩합니다."""

import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from hcgan.common import ROOT, digest, dump, guard, output, sha
from hcgan.data import source
from hcgan.geometry import coarse, decode_mask, read, roi_candidate

from .preprocess import localize_heatmap, normalized_bbox, transform

DEFAULT_CROP = (
    Path.home() / "MV/outputs/team_data_release_v2/MV_TEAM_DATA_RELEASE_v2/manifests/canonical.csv"
)
DEFAULT_SOURCE = (
    Path.home() / "MV/outputs/filename_class_resolution_v1/image_metadata_with_split.csv"
)
FIELDS = [
    "product_id",
    "category",
    "category_id",
    "view",
    "image_path",
    "mask_path",
    "status",
    "class_id",
    "width",
    "height",
    "x0",
    "y0",
    "x1",
    "y1",
    "split",
    "source_split",
    "crop_policy",
]


def connect(folder):
    """이미 준비한 DB는 읽기 전용 URI로 엽니다."""
    db = sqlite3.connect(f"file:{Path(folder).resolve() / 'data.sqlite'}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def prepare(data_root, folder, manifest=None, scope="dev_fixture", crop_manifest=DEFAULT_CROP):
    """최종 common 또는 명시적인 DEV_ONLY 부분집합을 준비합니다. 새 30K는 뽑지 않습니다."""
    folder = output(Path(folder) / "state.json").parent
    if (folder / "data.sqlite").exists():
        raise ValueError("기존 준비 결과를 덮지 않습니다. 새 --prepared 경로를 지정하세요.")
    if scope == "common" and not manifest:
        raise ValueError("공통 Train은 권위 있는 --manifest master_manifest.csv가 필요합니다.")
    manifest = Path(manifest or DEFAULT_SOURCE).expanduser()
    crops = Path(crop_manifest).expanduser()
    if not manifest.is_file():
        raise ValueError("실제 데이터 매니페스트 파일이 없습니다: " + str(manifest))
    if not crops.is_file():
        raise ValueError("기존 Crop 매니페스트 파일이 없습니다: " + str(crops))
    root = Path(data_root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("실제 --data-root가 없습니다.")
    mapping = json.loads((ROOT / "manifests/taxonomy.json").read_text())["name_to_id"]
    categories = sorted({k.split("/")[0] for k in mapping})
    if len(mapping) != 141:
        raise ValueError("원본 141 taxonomy가 필요합니다.")
    selected = None
    if scope == "dev_fixture":
        with (ROOT / "tests/fixtures/multiview/fixture_products.csv").open() as f:
            selected = {r["product_id"] for r in csv.DictReader(f)}
    db = sqlite3.connect(folder / "data.sqlite")
    db.row_factory = sqlite3.Row
    db.execute(
        "CREATE TABLE crop(image_path TEXT PRIMARY KEY,x0 INT,y0 INT,x1 INT,y1 INT,policy TEXT)"
    )
    with crops.open() as f:
        for r in csv.DictReader(f):
            path = r.get("source_relative_path") or r.get("image_path")
            db.execute(
                "INSERT INTO crop VALUES(?,?,?,?,?,?)",
                (
                    path,
                    int(r["crop_x0"]),
                    int(r["crop_y0"]),
                    int(r["crop_x1"]),
                    int(r["crop_y1"]),
                    r.get("selected_policy", "FROZEN_CROP"),
                ),
            )
    db.commit()
    db.execute(
        "CREATE TABLE views(product_id TEXT,category TEXT,category_id INT,view TEXT,image_path TEXT PRIMARY KEY,mask_path TEXT,status TEXT,class_id INT,width INT,height INT,x0 INT,y0 INT,x1 INT,y1 INT,split TEXT,source_split TEXT,crop_policy TEXT)"
    )
    source_counts = Counter()
    source_products = {}
    excluded = []
    with manifest.open() as f:
        reader = csv.DictReader(f)
        required = {"product_id", "category", "view", "status", "split", "mask_path"}
        if not required <= set(reader.fieldnames):
            raise ValueError("공통 CSV에 제품/품목/시점/라벨/split/mask_path가 필요합니다.")
        for r in reader:
            split = r["split"]
            source_counts[split] += 1
            pid = r["product_id"]
            cat = r["category"]
            view = r["view"]
            meta = source_products.setdefault(
                pid, {"split": split, "category": cat, "views": set()}
            )
            if meta["split"] != split or meta["category"] != cat or view in meta["views"]:
                raise ValueError("원본 제품 split/시점 중복 또는 품목 불일치")
            meta["views"].add(view)
            if split != "train" or (selected is not None and pid not in selected):
                continue
            if str(r.get("label_conflict", "False")).lower() == "true":
                excluded.append({"product_id": pid, "reason": "UNRESOLVED_LABEL_CONFLICT"})
                continue
            image = r.get("source_relative_path") or r.get("image_path")
            crop = db.execute("SELECT * FROM crop WHERE image_path=?", (image,)).fetchone()
            if crop is None:
                raise ValueError(f"기존 Crop 좌표가 없습니다: {image}")
            typ = r.get("defect_type") or r.get("defect_class")
            cid = mapping.get(f"{cat}/{typ}")
            if cid is None:
                raise ValueError(f"원본 class 정의와 다릅니다: {cat}/{typ}")
            if r.get("class_id", "") != "" and int(r["class_id"]) != cid:
                raise ValueError("공통 class_id를 변경할 수 없습니다.")
            w = int(r.get("width") or r.get("original_width"))
            h = int(r.get("height") or r.get("original_height"))
            if view not in ["C1", "C2", "C3", "C4", "C5"]:
                raise ValueError("유효하지 않은 시점")
            values = (
                pid,
                cat,
                categories.index(cat),
                view,
                image,
                r["mask_path"],
                r["status"],
                cid,
                w,
                h,
                crop["x0"],
                crop["y0"],
                crop["x1"],
                crop["y1"],
                "train",
                split,
                crop["policy"],
            )
            db.execute("INSERT INTO views VALUES(" + ",".join("?" for _ in FIELDS) + ")", values)
    if scope == "common" and (
        dict(source_counts) != {"train": 21000, "validation": 4500, "test": 4500}
        or len(source_products) != 6000
        or len({m["category"] for m in source_products.values()}) != 30
    ):
        raise ValueError(
            "공통 Benchmark30K 계약(30품목6000제품30000장/21000·4500·4500)에 맞지 않습니다."
        )
    incomplete = []
    for row in db.execute(
        "SELECT product_id,COUNT(*) AS n,COUNT(DISTINCT view) AS v FROM views GROUP BY product_id"
    ).fetchall():
        if row["n"] != 5 or row["v"] != 5:
            incomplete.append({"product_id": row["product_id"], "reason": "INCOMPLETE_FIVE_VIEW"})
            db.execute("DELETE FROM views WHERE product_id=?", (row["product_id"],))
    # 각 품목의 정상/NG 제품을 따로 섞고 source Train 안에서만 내부 검증을 떼어냅니다.
    groups = db.execute(
        "SELECT product_id,category,CASE WHEN SUM(status='NG')>0 THEN 'NG' ELSE 'OK' END AS status FROM views GROUP BY product_id ORDER BY category,product_id"
    ).fetchall()
    strata = {}
    for r in groups:
        strata.setdefault((r["category"], r["status"]), []).append(r["product_id"])
    for ids in strata.values():
        ids.sort(key=digest)
        valid = ids[: max(1, int(len(ids) * 0.2))] if len(ids) > 1 else []
        db.executemany(
            "UPDATE views SET split='internal_validation' WHERE product_id=?", [(p,) for p in valid]
        )
    db.execute("CREATE INDEX product_lookup ON views(product_id,view)")
    db.commit()
    products = db.execute(
        "SELECT product_id,category,category_id,split,CASE WHEN SUM(status='NG')>0 THEN 'NG' ELSE 'OK' END AS product_label,COUNT(*) AS views FROM views GROUP BY product_id ORDER BY category,product_id"
    ).fetchall()
    if not products:
        raise ValueError("실제 Train 제품이 없습니다.")
    counts = Counter(r["category"] for r in products)
    state = {
        "schema": "mv-scn-data-v2",
        "prior_coordinate": "FULL_IMAGE_NORMALIZED_THEN_EXPLICIT_LOCAL_CROP",
        "scope": "COMMON_TRAIN" if scope == "common" else "DEV_ONLY",
        "selection": scope,
        "data_root": str(root),
        "source_manifest": str(manifest.resolve()),
        "source_sha256": sha(manifest),
        "crop_manifest": str(crops.resolve()),
        "crop_sha256": sha(crops),
        "taxonomy_sha256": sha(ROOT / "manifests/taxonomy.json"),
        "image_size": 448,
        "heatmap_size": 64,
        "products": len(products),
        "images": len(products) * 5,
        "categories": dict(counts),
        "split_counts": dict(Counter(r["split"] for r in products)),
        "source_split_counts": dict(source_counts),
        "exclusions": excluded + incomplete,
        "task": "OBSERVED_RGB_DEFECT_LOCALIZATION_NOT_NORMAL_PLACEMENT",
        "normalization": "RGB_FLOAT01",
        "crop_policy": "FROZEN_SOURCE_CROP_THEN_BILINEAR_448_NO_EXTRA_CROP_NO_PAD",
    }
    state["manifest_hash"] = digest({k: v for k, v in state.items() if k != "data_root"})
    dump(folder / "state.json", state)
    with output(folder / "products.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(products[0].keys()))
        writer.writeheader()
        writer.writerows([dict(r) for r in products])
    db.close()
    return state


class SpatialDataset:
    """제품 경로만 보관하고 한 시점 RGB를 448로 직접 불러옵니다. GT는 모델 입력에서 분리합니다."""

    def __init__(self, folder, split="train", roi_policy="legacy"):
        self.roi_policy = roi_policy
        if roi_policy not in ("legacy", "none", "silhouette_v1"):
            raise ValueError("알 수 없는 ROI 정책입니다.")
        self.folder = Path(folder).resolve()
        self.state = json.loads((self.folder / "state.json").read_text())
        self.db = connect(self.folder)
        self.products = [
            dict(r)
            for r in self.db.execute(
                "SELECT product_id,category,category_id,CASE WHEN SUM(status='NG')>0 THEN 'NG' ELSE 'OK' END AS status,SUM(status='OK' OR mask_path!='') AS label_candidates FROM views WHERE split=? GROUP BY product_id ORDER BY category,status,product_id",
                (split,),
            )
        ]
        self.split = split
        self.prior_manifest = self.folder / "heatmaps/manifest.json"
        self.excluded_products = []
        if split == "train" and self.prior_manifest.exists():
            included = set()
            for marker in (self.folder / "heatmaps").glob("*/complete.json"):
                included.update(json.loads(marker.read_text()).get("included_products", []))
            self.excluded_products = [
                p["product_id"] for p in self.products if p["product_id"] not in included
            ]
            self.products = [p for p in self.products if p["product_id"] in included]

    def __len__(self):
        return len(self.products)

    def rows(self, pid):
        return [
            dict(r)
            for r in self.db.execute("SELECT * FROM views WHERE product_id=? ORDER BY view", (pid,))
        ]

    def iter_views(self, index, with_prior=True, leave_one_out=True, view_ids=None):
        """UNKNOWN은 음성 정답이 아닙니다. target/morphology 통계는 지도용으로만 반환합니다."""
        if with_prior and self.roi_policy != "legacy":
            raise ValueError(
                "새 ROI는 기존 prior와 혼용할 수 없습니다. 별도 새 버전 prior를 사용하세요."
            )
        p = self.products[index]
        for r in self.rows(p["product_id"]):
            if view_ids is not None and r["view"] not in view_ids:
                continue
            # 기본 보호 한도는 유지하고, 연구 실행이 더 낮거나 명시적인 한도를 설정할 수 있습니다.
            guard(getattr(self, "rss_limit_mb", 3072), getattr(self, "min_available_mb", 1536))
            rgb = read(source(self.state["data_root"], r["image_path"]))
            if rgb.shape[:2] != (r["height"], r["width"]):
                raise ValueError("원본 이미지 크기가 매니페스트와 다릅니다.")
            mask = (
                decode_mask(read(source(self.state["data_root"], r["mask_path"]), True))
                if r["mask_path"]
                else None
            )
            known = mask is not None or r["status"] == "OK"
            if mask is None and known:
                mask = np.zeros(rgb.shape[:2], bool)
            if self.roi_policy == "legacy":
                roi = roi_candidate(rgb)
            elif self.roi_policy == "none":
                # RGB 전용 모델은 ROI를 계산하거나 입력하지 않습니다. 이 빈 값은 표면 정답이 아닙니다.
                roi = np.zeros(rgb.shape[:2], bool)
            else:
                from .regions import product_regions

                roi = product_regions(rgb)["product_roi"]
            crop = [r[k] for k in ["x0", "y0", "x1", "y1"]]
            image, m, roi448, flags = transform(rgb, mask, roi, crop)
            x0, y0, x1, y1 = crop
            raw = mask[y0:y1, x0:x1] if mask is not None else np.zeros((y1 - y0, x1 - x0), bool)
            roi64 = cv2.resize(roi.astype(np.uint8), (64, 64), interpolation=0) > 0
            full_positive = coarse(mask, 64) if mask is not None else np.zeros((64, 64), bool)
            pos64 = coarse(raw, 64)
            local_positive = bool(raw.any())
            label_known = known and not (flags["crop_removed_pixels"] and not local_positive)
            heat = np.zeros((5, 64, 64), np.float32)
            if with_prior:
                path = self.folder / f"heatmaps/{r['category']}/{r['view']}.npz"
                if not path.exists():
                    raise ValueError("Train 전용 prior가 없습니다. build-priors를 실행하세요.")
                with np.load(path) as z:
                    pos = z["positive"].copy()
                    count = z["known"].copy()
                if self.split == "train" and leave_one_out and known:
                    pos -= full_positive & roi64
                    count -= roi64
                if (pos < 0).any() or (count < 0).any() or (pos > count).any():
                    raise ValueError("prior 관측 count/LOO 불일치")
                h = np.zeros((64, 64), np.float32)
                np.divide(pos, count, out=h, where=count > 0)
                conf = np.minimum(count / 5, 1)
                heat = np.stack(
                    [h, conf, conf * (1 - h) ** 2, (count >= 5) & (pos == 0), count > 0]
                ).astype(np.float32)
            if with_prior:
                heat = localize_heatmap(heat, rgb.shape[:2], crop)
            heat_valid = heat[1] > 0
            center, center_valid = normalized_bbox(m[0, 0].numpy())
            # 면적/폭/높이/방향/형상 등의 실제 통계는 정답일 뿐 encoder 입력으로 전달하지 않습니다.
            morph = np.zeros(10, np.float32)
            morph[0] = float(m.float().mean())
            morph[1:3] = center[2:]
            if m.any():
                binary = m[0, 0].numpy().astype(np.uint8)
                moments = cv2.moments(binary)
                angle = 0.5 * np.arctan2(2 * moments["mu11"], moments["mu20"] - moments["mu02"])
                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                contour = max(contours, key=cv2.contourArea)
                perimeter = cv2.arcLength(contour, True)
                area = cv2.contourArea(contour)
                hull = max(cv2.contourArea(cv2.convexHull(contour)), 1.0)
                morph[3:] = [
                    np.sin(angle),
                    np.cos(angle),
                    min(1, float(max(center[2:]) / max(min(center[2:]), 1 / 448)) / 20),
                    min(1, 4 * np.pi * area / max(perimeter**2, 1)),
                    1 - min(1, area / hull),
                    0,
                    0,
                ]
                # 마지막2개(강도/복합 의미)는 실제 정답이 없어 loss에서 제외합니다.
            vis_valid = label_known
            yield {
                "image": image,
                "roi": roi448.float(),
                "heat": torch.tensor(heat)[None],
                "heat_valid": torch.tensor(heat_valid)[None, None],
                "mask": m.float(),
                "mask_valid": label_known and not flags["mask_erased"],
                "visibility": float(local_positive),
                "visibility_valid": vis_valid,
                "spatial_target": torch.tensor(pos64, dtype=torch.float32)[None, None],
                "spatial_valid": label_known,
                "coordinates": torch.tensor(center)[None],
                # 관측 bbox는 분석값일 뿐 동일 불량의 cross-view 대응 정답이 아닙니다.
                "coordinate_valid": False,
                "observed_bbox_valid": center_valid and known and not flags["mask_erased"],
                "morphology": torch.tensor(morph)[None],
                "morphology_valid": center_valid and known,
                "roi_valid": self.roi_policy != "none"
                and known
                and not (m.bool() & ~roi448).any().item(),
                "roi_review_status": "REVIEW_REQUIRED"
                if self.roi_policy != "none"
                else "NOT_COMPUTED",
                "valid_learning_mask": torch.full_like(
                    m, bool(label_known and not flags["mask_erased"])
                ),
                "row": r,
                "transform": flags,
                "_prior_full_roi": roi64,
                "_prior_full_positive": full_positive,
                "_prior_known": known,
                "native_positive": int(raw.sum()),
                "category_id": r["category_id"],
            }


def build_priors(folder, max_products=None):
    """각 품목/시점의 Train 제품만 누적합니다. 내부 검증과 원본 Val/Test는 쓰지 않습니다."""
    data = SpatialDataset(folder, "train")
    folder = data.folder
    records = []
    categories = sorted({p["category"] for p in data.products})
    for cat in categories:
        marker = folder / f"heatmaps/{cat}/complete.json"
        fingerprint = digest(
            [data.state["manifest_hash"], cat, max_products, "prior-full-original-v2"]
        )
        if marker.exists() and json.loads(marker.read_text())["fingerprint"] == fingerprint:
            records += json.loads(marker.read_text())["groups"]
            continue
        arrays = {
            v: {k: np.zeros((64, 64), np.int32) for k in ["positive", "known", "unknown"]}
            for v in ["C1", "C2", "C3", "C4", "C5"]
        }
        done = 0
        errors = []
        included = []
        for i, p in enumerate(data.products):
            if p["category"] != cat:
                continue
            if max_products is not None and done >= max_products:
                break
            # 한 제품을 전부 성공한 뒤에만 누적하여 재시도 시 중복 합산하지 않습니다.
            try:
                frames = list(data.iter_views(i, with_prior=False))
            except ValueError as exc:
                errors.append({"product_id": p["product_id"], "error": str(exc)})
                continue
            for f in frames:
                a = arrays[f["row"]["view"]]
                r64 = f["_prior_full_roi"]
                if f["_prior_known"]:
                    a["known"] += r64
                    a["positive"] += f["_prior_full_positive"] & r64
                else:
                    a["unknown"] += r64
            done += 1
            included.append(p["product_id"])
        if errors:
            dump(folder / f"heatmaps/{cat}/errors.json", errors)
        if not done:
            raise ValueError(f"{cat}: 유효한 Train 제품이 없습니다. ROI/데이터 오류를 검토하세요.")
        cat_records = []
        for view, a in arrays.items():
            path = output(folder / f"heatmaps/{cat}/{view}.npz")
            np.savez_compressed(path, **a)
            cat_records.append(
                {
                    "category": cat,
                    "view": view,
                    "products": done,
                    "sha256": sha(path),
                    "path": str(path.relative_to(folder)),
                }
            )
        dump(
            marker,
            {
                "fingerprint": fingerprint,
                "groups": cat_records,
                "errors": errors,
                "included_products": included,
            },
        )
        records += cat_records
    dump(
        folder / "heatmaps/manifest.json",
        {
            "data_hash": data.state["manifest_hash"],
            "groups": records,
            "scope": data.state["scope"],
            "database_sha256": sha(folder / "data.sqlite"),
            "split": "train",
            "max_products": max_products,
        },
    )
    return {"groups": len(records), "scope": data.state["scope"]}
