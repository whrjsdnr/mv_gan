"""30품목 메타데이터 전수 집계와 제품별 재개 가능한 실제 마스크 분석을 분리합니다."""

import json
import sqlite3
import time
from pathlib import Path

import numpy as np

from hcgan.common import dump, guard, output
from hcgan.geometry import instances

from .data import SpatialDataset, connect


def metadata_report(folder, destination):
    """메타데이터 전수검사는 PNG를 읽었다는 뜻이 아닙니다. 제공 여부와 양성 관측을 구분합니다."""
    db = connect(folder)
    state = json.loads((Path(folder) / "state.json").read_text())
    categories = [
        dict(r)
        for r in db.execute(
            "SELECT category,COUNT(*) AS images,COUNT(DISTINCT product_id) AS products,SUM(mask_path!='') AS provided_masks,SUM(status='NG' AND mask_path='') AS missing_ng_masks FROM views GROUP BY category"
        )
    ]
    classes = [
        dict(r)
        for r in db.execute(
            "SELECT category,class_id,view,COUNT(*) AS images,SUM(mask_path!='') AS provided_masks FROM views WHERE split='train' GROUP BY category,class_id,view"
        )
    ]
    overlap = db.execute(
        "SELECT product_id FROM views GROUP BY product_id HAVING COUNT(DISTINCT split)>1"
    ).fetchall()
    result = {
        "scope": state["scope"],
        "categories": categories,
        "class_view_counts": classes,
        "products": state["products"],
        "images": state["images"],
        "train_validation_product_overlap": len(overlap),
        "pixel_decoded": False,
        "actual_positive_presence": "NOT_MEASURED_FROM_METADATA",
        "source_train_only": True,
        "geometry": "NO_CAMERA_CALIBRATION_CAD_DEPTH_OR_CROSS_VIEW_INSTANCE_IDS_AVAILABLE",
    }
    dump(destination, result)
    return result


def analyze_pixels(folder, destination, max_products=None, max_seconds=300, resume=True):
    """분석 DB에 제품별 결과를 저장해 중단 후 이어갑니다. 모든 이미지를 메모리에 올리지 않습니다."""
    data = SpatialDataset(folder)
    dest = output(Path(destination) / "state.json").parent
    db = sqlite3.connect(dest / "analysis.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS metadata(hash TEXT)")
    db.execute(
        "CREATE TABLE IF NOT EXISTS products(product_id TEXT PRIMARY KEY,payload TEXT,error TEXT)"
    )
    old = db.execute("SELECT hash FROM metadata").fetchone()
    if old and old[0] != data.state["manifest_hash"]:
        raise ValueError("분석 재개 시 입력 버전이 달라졌습니다.")
    if not old:
        db.execute("INSERT INTO metadata VALUES(?)", (data.state["manifest_hash"],))
        db.commit()
    start = time.monotonic()
    new = 0
    for i, p in enumerate(data.products):
        guard()
        if (
            max_products is not None and new >= max_products
        ) or time.monotonic() - start >= max_seconds:
            break
        if (
            db.execute("SELECT 1 FROM products WHERE product_id=?", (p["product_id"],)).fetchone()
            and resume
        ):
            continue
        observations = []
        error = ""
        try:
            for frame in data.iter_views(i, with_prior=False):
                m = frame["mask"][0, 0].numpy().astype(bool)
                components = instances(m) if m.any() else []
                observations.append(
                    {
                        "view": frame["row"]["view"],
                        "class_id": frame["row"]["class_id"],
                        "mask_known": frame["mask_valid"],
                        "visibility_known": frame["visibility_valid"],
                        "observed_presence": frame["visibility"]
                        if frame["visibility_valid"]
                        else None,
                        "area_448": int(m.sum()),
                        "components": components,
                        "coordinate_transform": frame["transform"],
                        "roi_defect_outside_pixels": int(
                            (m & ~frame["roi"][0, 0].numpy().astype(bool)).sum()
                        ),
                    }
                )
        except ValueError as exc:
            error = str(exc)
        db.execute(
            "INSERT OR REPLACE INTO products VALUES(?,?,?)",
            (p["product_id"], json.dumps(observations), error),
        )
        db.commit()
        new += 1
    # 누적 결과도 제품 한 개씩 읽어서 메모리 사용량을 고정합니다.
    positive = np.zeros((5, 5), int)
    known = np.zeros((5, 5), int)
    erased = 0
    decoded = 0
    failures = []
    instance_count = 0
    for pid, payload, error in db.execute("SELECT * FROM products"):
        if error:
            failures.append({"product_id": pid, "error": error})
            continue
        obs = json.loads(payload)
        decoded += 1
        for a in range(5):
            erased += int(obs[a]["coordinate_transform"]["mask_erased"])
            instance_count += len(obs[a]["components"])
            for b in range(5):
                if obs[a]["visibility_known"] and obs[b]["visibility_known"]:
                    known[a, b] += 1
                    positive[a, b] += int(
                        obs[a]["observed_presence"] and obs[b]["observed_presence"]
                    )
    ratios = np.full((5, 5), np.nan)
    np.divide(positive, known, out=ratios, where=known > 0)
    result = {
        "products_decoded": decoded,
        "images_decoded": decoded * 5,
        "instances": instance_count,
        "mask_erased_views": erased,
        "source_products": len(data),
        "complete": decoded + len(failures) == len(data),
        "failures": failures,
        "coobserved_positive": positive.tolist(),
        "coobserved_known": known.tolist(),
        "coobserved_probability": np.where(known > 0, ratios, None).tolist(),
        "relation": "PRODUCT_LEVEL_OBSERVATION_NOT_SAME_DEFECT_INSTANCE",
        "coordinate_error": "N/A_NO_CORRESPONDENCE_GT",
    }
    dump(dest / "state.json", result)
    return result
