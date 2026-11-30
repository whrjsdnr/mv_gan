"""공통30K master manifest를 재현 가능하게 생성합니다. 원본 Val/Test 풀은 건드리지 않습니다.

정책: 30품목×200제품=6000제품×5시점=30000이미지, 제품 단위 Train70/Validation15/Test15.
원본(source) split 중 Train 풀에서만 뽑습니다. 원본 Validation/Test는 다른 실험이 쓰고 있어
공통 Benchmark로 재배정하지 않습니다. 선택은 seed digest 순서로 재현 가능하며 클래스 정의는
기존 141개(불량111+정상30)를 그대로 씁니다. Test는 학습/prior/모델 선정에 쓰지 않습니다.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from hcgan.common import ROOT, digest, dump, output, sha

SPLITS = ("train", "validation", "test")
PER_CATEGORY = 200
RATIOS = (0.70, 0.15, 0.15)


def load_source_train(source_csv):
    """원본 Train 행만 읽어 제품 단위로 묶습니다. 원본 Val/Test는 읽기만 하고 쓰지 않습니다."""
    products = {}
    with Path(source_csv).open() as f:
        reader = csv.DictReader(f)
        required = {
            "image_path",
            "mask_path",
            "product_id",
            "category",
            "view",
            "status",
            "defect_type",
            "split",
            "width",
            "height",
            "label_conflict",
        }
        if not required <= set(reader.fieldnames):
            raise ValueError(
                f"원본 CSV에 필요한 열이 없습니다: {sorted(required - set(reader.fieldnames))}"
            )
        for row in reader:
            if row["split"] != "train":
                continue
            pid = row["product_id"]
            product = products.setdefault(
                pid,
                {
                    "product_id": pid,
                    "category": row["category"],
                    "status": row["status"],
                    "defect_type": row["defect_type"],
                    "conflict": False,
                    "views": {},
                },
            )
            if product["category"] != row["category"] or product["status"] != row["status"]:
                raise ValueError(f"제품 메타데이터가 시점마다 다릅니다: {pid}")
            if row["view"] in product["views"]:
                raise ValueError(f"시점이 중복됩니다: {pid} {row['view']}")
            if str(row["label_conflict"]).lower() == "true":
                product["conflict"] = True
            product["views"][row["view"]] = row
    return products


def select_products(products, taxonomy, seed, per_category=PER_CATEGORY):
    """품목별로 완전한5시점 제품을 digest 순서로 고릅니다. 유형 커버리지를 먼저 맞춥니다."""
    mapping = taxonomy["name_to_id"]
    by_category = defaultdict(list)
    for product in products.values():
        if product["conflict"] or set(product["views"]) != {"C1", "C2", "C3", "C4", "C5"}:
            continue
        if f"{product['category']}/{product['defect_type']}" not in mapping:
            raise ValueError(
                f"기존141 taxonomy에 없는 클래스입니다: {product['category']}/{product['defect_type']}"
            )
        by_category[product["category"]].append(product)
    if len(by_category) != 30:
        raise ValueError(f"30품목이 필요합니다: {len(by_category)}")
    selected = {}
    coverage_notes = []
    for category, candidates in sorted(by_category.items()):
        ordered = sorted(candidates, key=lambda p: digest(f"{seed}:{category}:{p['product_id']}"))
        if len(ordered) < per_category:
            raise ValueError(f"{category}: 완전한5시점 제품이 {len(ordered)}개뿐입니다.")
        chosen = ordered[:per_category]
        # 소수 유형이 선택에서 빠지면 가장 흔한 유형의 마지막 제품과 바꿉니다.
        types_in = {p["defect_type"] for p in chosen}
        for missing in sorted({p["defect_type"] for p in ordered} - types_in):
            incoming = next(p for p in ordered if p["defect_type"] == missing)
            counts = Counter(p["defect_type"] for p in chosen)
            donor = max(
                (p for p in chosen if counts[p["defect_type"]] > 1),
                key=lambda p: (counts[p["defect_type"]], digest(f"{seed}:donor:{p['product_id']}")),
            )
            chosen[chosen.index(donor)] = incoming
            coverage_notes.append(
                {
                    "category": category,
                    "added_type": missing,
                    "removed_product": donor["product_id"],
                }
            )
        selected[category] = sorted(
            chosen, key=lambda p: digest(f"{seed}:split:{category}:{p['product_id']}")
        )
    return selected, coverage_notes


def build_common30k(source_csv, destination, seed=42, per_category=PER_CATEGORY):
    """공통30K master_manifest.csv와 해시/요약을 생성합니다. 기존 파일을 덮지 않습니다."""
    destination = output(Path(destination) / "master_manifest.csv").parent
    if (destination / "master_manifest.csv").exists():
        raise ValueError("기존 master manifest를 덮지 않습니다. 새 경로를 사용하세요.")
    taxonomy = json.loads((ROOT / "manifests/taxonomy.json").read_text())
    products = load_source_train(source_csv)
    selected, coverage_notes = select_products(products, taxonomy, seed, per_category)
    train_n = int(per_category * RATIOS[0])
    val_n = int(per_category * RATIOS[1])
    mapping = taxonomy["name_to_id"]
    rows = []
    split_status = defaultdict(Counter)
    split_types = defaultdict(Counter)
    for category, chosen in selected.items():
        assignment = (
            [("train", p) for p in chosen[:train_n]]
            + [("validation", p) for p in chosen[train_n : train_n + val_n]]
            + [("test", p) for p in chosen[train_n + val_n :]]
        )
        for split, product in assignment:
            split_status[split][product["status"]] += 1
            split_types[split][f"{category}/{product['defect_type']}"] += 1
            for view in ["C1", "C2", "C3", "C4", "C5"]:
                row = product["views"][view]
                rows.append(
                    {
                        "image_path": row["image_path"],
                        "mask_path": row["mask_path"],
                        "product_id": product["product_id"],
                        "category": category,
                        "view": view,
                        "status": product["status"],
                        "defect_type": product["defect_type"],
                        "class_id": mapping[f"{category}/{product['defect_type']}"],
                        "split": split,
                        "width": row["width"],
                        "height": row["height"],
                        "label_conflict": "False",
                    }
                )
    fields = list(rows[0].keys())
    with (destination / "master_manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    all_types = set(mapping.keys())
    covered = set().union(*[set(v) for v in split_types.values()])
    summary = {
        "schema": "common30k-master-v1",
        "seed": seed,
        "per_category": per_category,
        "ratios": dict(zip(SPLITS, RATIOS)),
        "source_csv": str(Path(source_csv).resolve()),
        "source_sha256": sha(source_csv),
        "taxonomy_sha256": sha(ROOT / "manifests/taxonomy.json"),
        "manifest_sha256": sha(destination / "master_manifest.csv"),
        "products": sum(len(v) for v in selected.values()),
        "images": len(rows),
        "split_products": {s: sum(split_status[s].values()) for s in SPLITS},
        "split_images": {s: sum(split_status[s].values()) * 5 for s in SPLITS},
        "split_status": {s: dict(split_status[s]) for s in SPLITS},
        "taxonomy_classes": len(mapping),
        "classes_covered": len(covered),
        "classes_missing": sorted(all_types - covered),
        "coverage_swaps": coverage_notes,
        "test_usage_policy": "TEST_NEVER_USED_FOR_TRAINING_PRIORS_OR_MODEL_SELECTION",
        "source_pool": "SOURCE_TRAIN_ONLY_ORIGINAL_VAL_TEST_UNTOUCHED",
    }
    dump(destination / "summary.json", summary)
    return summary
