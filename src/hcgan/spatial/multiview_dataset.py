"""개발자 A: 원본을 복사하지 않고 같은 제품의 C1~C5 경로만 묶습니다."""

import json
from pathlib import Path

import pandas as pd

from hcgan.common import ROOT, digest, dump, output, sha
from hcgan.contracts import VIEWS, MultiViewProduct
from hcgan.data import DEFAULT_METADATA, DEFAULT_TAXONOMY, source
from hcgan.geometry import decode_mask, instances, read

FIXTURE = ROOT / "tests/fixtures/multiview"


def build_fixture(metadata=DEFAULT_METADATA, per_category=8):
    """공통 30K가 없을 때 기존 Train에서만 DEV_ONLY 제품 24개를 고릅니다.

    마스크가 없는 NG 시점은 '불량 없음'이 아니라 UNKNOWN입니다.
    CSV에는 상대 경로만 넣으므로 팀원의 데이터 폴더 위치가 달라도 사용할 수 있습니다.
    """
    d = pd.read_csv(metadata, keep_default_na=False)
    d = d[d.split.eq("train") & d.category.isin(["toothbrush", "pcb", "bottle_cap"])].copy()
    mapping = json.loads(DEFAULT_TAXONOMY.read_text())["name_to_id"]
    categories = sorted({k.split("/")[0] for k in mapping})
    groups = []
    for product_id, g in d.groupby("product_id"):
        if len(g) != 5 or set(g.view) != set(VIEWS):
            continue
        groups.append(
            {
                "product_id": product_id,
                "category": g.iloc[0].category,
                "status": g.iloc[0].status,
                "defect_type": g.iloc[0].defect_type,
                "provided": int(g.mask_path.ne("").sum()),
            }
        )
    candidates = pd.DataFrame(groups)
    selected = []
    for category, g in candidates.groupby("category"):
        chosen = g[g.status.eq("OK")].sort_values("product_id").head(2).product_id.tolist()
        ng = g[g.status.eq("NG")].sort_values("product_id")
        # 한 시점 관측, 여러 시점 관측, 누락 사례와 유형 다양성을 우선합니다.
        buckets = [
            ng[ng.provided.eq(1)],
            ng[ng.provided.between(2, 4)],
            ng[ng.provided.eq(5)],
            ng[ng.provided.eq(0)],
        ]
        buckets += [part for _, part in ng.groupby("defect_type")]
        for bucket in buckets:
            for pid in bucket.product_id:
                if pid not in chosen:
                    chosen.append(pid)
                    break
        for pid in ng.product_id:
            if len(chosen) >= per_category:
                break
            if pid not in chosen:
                chosen.append(pid)
        selected.extend(chosen[:per_category])
    # 원본 Train의 다른 시점까지 포함하되 split이나 클래스 ID를 바꾸지 않습니다.
    d = d[d.product_id.isin(selected)].copy()
    views = []
    products = []
    conditions = []
    for pid, g in d.groupby("product_id"):
        g = g.set_index("view").loc[list(VIEWS)].reset_index()
        known_positive = []
        unknown = []
        areas = []
        aspects = []
        components = []
        for r in g.to_dict("records"):
            present = False
            area = 0.0
            aspect = 0.0
            count = 0
            annotation = "KNOWN_NORMAL" if r["status"] == "OK" else "MISSING_MASK"
            visibility = "NOT_VISIBLE" if r["status"] == "OK" else "UNKNOWN"
            if r["mask_path"]:
                # 실제 PNG를 순차적으로 읽습니다. 전체 이미지 캐시는 만들지 않습니다.
                raw = read(source(Path.home() / "MV/dataset", r["mask_path"]), True)
                m = decode_mask(raw)
                present = bool(m.any())
                annotation = "KNOWN_MASK"
                visibility = "VISIBLE" if present else "NOT_VISIBLE"
                area = float(m.mean())
                comps = instances(m)
                count = len(comps)
                if comps:
                    aspect = max(max(c["aspect_ratio"], 1 / c["aspect_ratio"]) for c in comps)
            if present:
                known_positive.append(r["view"])
            if visibility == "UNKNOWN":
                unknown.append(r["view"])
            areas.append(area)
            aspects.append(aspect)
            components.append(count)
            views.append(
                {
                    "product_id": pid,
                    "category": r["category"],
                    "category_id": categories.index(r["category"]),
                    "view_id": r["view"],
                    "image_path": r["image_path"],
                    "mask_path": r["mask_path"],
                    "roi_path": "",
                    "height": int(r["height"]),
                    "width": int(r["width"]),
                    "source_image_label": r["status"],
                    "view_label": "NG"
                    if visibility == "VISIBLE"
                    else "OK"
                    if visibility == "NOT_VISIBLE"
                    else "UNKNOWN",
                    "annotation_status": annotation,
                    "observed_visibility": visibility,
                    "class_id": mapping[f"{r['category']}/{r['defect_type']}"],
                    "mask_area_ratio": area,
                    "component_count": count,
                    "max_bbox_aspect": aspect,
                    "split": "train",
                    "scope": "DEV_ONLY",
                }
            )
        tags = []
        if g.iloc[0].status == "OK":
            tags.append("NORMAL_FIVE_VIEW")
        if len(known_positive) == 1:
            tags.append("ONE_OBSERVED_POSITIVE_VIEW")
        if len(known_positive) > 1:
            tags.append("MULTIPLE_OBSERVED_POSITIVE_VIEWS")
        if any(0 < a < 0.001 for a in areas):
            tags.append("SMALL_DEFECT")
        if max(aspects, default=0) > 5:
            tags.append("ELONGATED_SHAPE_CANDIDATE")
        if max(components, default=0) > 1:
            tags.append("MULTIPLE_COMPONENTS")
        if unknown:
            tags.append("MISSING_OR_UNKNOWN")
        # 불규칙한 형상은 클래스 이름만으로 확정하지 않고 마스크 분석 후보로 남깁니다.
        if any(a > 0.001 for a in areas):
            tags.append("IRREGULAR_SHAPE_REVIEW_CANDIDATE")
        product = {
            "product_id": pid,
            "category": g.iloc[0].category,
            "category_id": categories.index(g.iloc[0].category),
            "product_label": g.iloc[0].status,
            "split": "train",
            "scope": "DEV_ONLY",
            "view_count": 5,
            "known_positive_views": json.dumps(known_positive),
            "unknown_views": json.dumps(unknown),
            "case_tags": ";".join(tags),
        }
        products.append(product)
        conditions.append(
            {
                "product_id": pid,
                "shared_defect_instance_id": None,
                "geometry_status": "UNAVAILABLE",
                "note": "실제 시점 간 동일 불량 인스턴스 ID가 없어 공통 불량 정답을 만들지 않았습니다.",
                "case_tags": tags,
            }
        )
    for name, rows in [("fixture_products", products), ("fixture_views", views)]:
        output(f"tests/fixtures/multiview/{name}.csv").write_text(
            pd.DataFrame(rows).to_csv(index=False)
        )
    dump("tests/fixtures/multiview/fixture_conditions.json", conditions)
    hashes = {
        p.name: sha(p)
        for p in FIXTURE.glob("*")
        if p.name in ["fixture_products.csv", "fixture_views.csv", "fixture_conditions.json"]
    }
    dump(
        "tests/fixtures/multiview/fixture_manifest_sha256.json",
        {
            "files": hashes,
            "source_manifest_sha256": sha(metadata),
            "source_taxonomy_sha256": sha(DEFAULT_TAXONOMY),
            "scope": "DEV_ONLY",
            "data_root_policy": "사용자별 --data-root; 이미지 미포함",
        },
    )
    expected = {
        "products": len(products),
        "views": len(views),
        "categories": sorted({p["category"] for p in products}),
        "complete_five_views": True,
        "train_only": True,
        "scope": "DEV_ONLY",
        "case_counts": {
            tag: sum(tag in p["case_tags"] for p in products)
            for tag in sorted({t for p in products for t in p["case_tags"].split(";") if t})
        },
        "limitations": [
            "ONE_OBSERVED_POSITIVE는 다른 시점의 무결함을 증명하지 않습니다.",
            "긴 BBox는 스크래치 의미의 확정이 아닙니다. 동일 불량 ID·보정·CAD·깊이 없음.",
        ],
    }
    dump("tests/fixtures/multiview/fixture_expected_results.json", expected)
    return expected


def load_products(fixture_dir=FIXTURE):
    """팀원 데이터 경로와 무관하게 같은 제품 목록/순서/버전을 읽습니다."""
    fixture_dir = Path(fixture_dir)
    hashes = json.loads((fixture_dir / "fixture_manifest_sha256.json").read_text())["files"]
    for name, expected in hashes.items():
        if sha(fixture_dir / name) != expected:
            raise ValueError(f"Fixture SHA256 불일치: {name}")
    views = pd.read_csv(fixture_dir / "fixture_views.csv", keep_default_na=False)
    products = pd.read_csv(fixture_dir / "fixture_products.csv", keep_default_na=False)
    manifest_hash = digest(hashes)
    result = []
    for r in products.to_dict("records"):
        g = views[views.product_id.eq(r["product_id"])].set_index("view_id").loc[list(VIEWS)]
        p = MultiViewProduct(
            product_id=r["product_id"],
            category_id=int(r["category_id"]),
            category_name=r["category"],
            split=r["split"],
            view_ids=VIEWS,
            image_paths=tuple(g.image_path),
            mask_paths=tuple(x or None for x in g.mask_path),
            roi_paths=tuple(x or None for x in g.roi_path),
            image_shapes=tuple(zip(g.height.astype(int), g.width.astype(int))),
            product_label=r["product_label"],
            view_labels=tuple(g.view_label),
            annotation_status=tuple(g.annotation_status),
            manifest_hash=manifest_hash,
            scope=r["scope"],
        )
        result.append(p.validate())
    return result


def validate_fixture(data_root=None):
    """파일 버전과 제품 계약을 검사하고, 경로가 주어지면 실제 원본 존재도 검사합니다."""
    products = load_products()
    if data_root:
        for p in products:
            for path in [*p.image_paths, *[x for x in p.mask_paths if x]]:
                source(data_root, path)
    return {
        "products": len(products),
        "views": len(products) * 5,
        "scope": "DEV_ONLY",
        "train_only": all(p.split == "train" for p in products),
        "actual_paths_checked": bool(data_root),
    }
