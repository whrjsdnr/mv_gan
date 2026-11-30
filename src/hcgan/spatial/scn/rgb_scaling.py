"""공통 매니페스트 승인과 고정 독립 Validation을 검증합니다. 승인 문서를 자동 생성하지 않습니다."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from hcgan.common import ROOT, digest, dump, output, sha

from .data import SpatialDataset


def approval_status(master, approval=None):
    """파일 존재/명칭은 승인이 아닙니다. 사용자·팀이 제공한 해당 SHA의 명시적 승인 기록을 요구합니다."""
    fingerprint = sha(master)
    if approval is None or not Path(approval).exists():
        return {
            "status": "UNAPPROVED_LOCAL_CANDIDATE",
            "manifest_sha256": fingerprint,
            "reason": "해당 SHA에 대한 명시적 승인 기록 없음",
        }
    document = json.loads(Path(approval).read_text())
    approved = (
        document.get("status") == "APPROVED"
        and document.get("manifest_sha256") == fingerprint
        and bool(document.get("approved_by"))
        and bool(document.get("approved_at"))
    )
    return {
        "status": "APPROVED" if approved else "INVALID_APPROVAL_RECORD",
        "manifest_sha256": fingerprint,
        "approval_sha256": sha(approval),
    }


def require_approval(master, approval):
    """실제 장시간 학습 직전에 검사합니다. 미승인 후보를 공통 benchmark로 승격시키지 않습니다."""
    status = approval_status(master, approval)
    if status["status"] != "APPROVED":
        raise ValueError(
            "공통 매니페스트가 승인되지 않았습니다. 승인된 SHA와 승인 기록을 먼저 확인하세요."
        )


def inspect_master(master):
    """픽셀을 읽지 않고30K 구조·제품 분할·C1~C5·141 ID를 전수 검사합니다."""
    taxonomy = json.loads((ROOT / "manifests/taxonomy.json").read_text())["name_to_id"]
    products = {}
    counts = Counter()
    errors = []
    normal_train = 0
    with Path(master).open() as f:
        for row in csv.DictReader(f):
            pid = row["product_id"]
            p = products.setdefault(
                pid, {"category": row["category"], "split": row["split"], "views": set()}
            )
            if p["split"] != row["split"]:
                errors.append(f"제품 분할 중복:{pid}")
            if row["view"] in p["views"]:
                errors.append(f"시점 중복:{pid}")
            p["views"].add(row["view"])
            counts[row["split"]] += 1
            expected = taxonomy.get(f"{row['category']}/{row['defect_type']}")
            if expected is None or int(row["class_id"]) != int(expected):
                errors.append(f"클래스 ID 불일치:{pid}")
            normal_train += int(row["split"] == "train" and row["status"] == "OK")
    for pid, p in products.items():
        if p["views"] != {"C1", "C2", "C3", "C4", "C5"}:
            errors.append(f"불완전 시점:{pid}")
    return {
        "products": len(products),
        "images": sum(counts.values()),
        "split_images": dict(counts),
        "categories": len({p["category"] for p in products.values()}),
        "errors": errors,
        "normal_train_images": normal_train,
        "normal_train_target": 10500,
        "normal_train_target_met": normal_train == 10500,
        "taxonomy_hash": sha(ROOT / "manifests/taxonomy.json"),
    }


def plan(prepared, master, destination, approval=None):
    """기존60 Validation/cohort가 유효하면 재사용합니다.4200 전체와 내부 holdout의 충돌은 차단합니다."""
    train = SpatialDataset(prepared, "train")
    valid = SpatialDataset(prepared, "internal_validation")
    train_ids = {p["product_id"] for p in train.products}
    valid_ids = {p["product_id"] for p in valid.products}
    if train_ids & valid_ids:
        raise ValueError("Train/내부 Validation 제품 누수")
    old = ROOT / "artifacts/spatial/scn/scaling"
    oldval = old / "validation_60.json"
    if oldval.exists():
        fixed = json.loads(oldval.read_text())["product_ids"]
        if len(set(fixed)) != 60 or not set(fixed) <= valid_ids:
            raise ValueError("기존 고정 Validation이 현재 데이터와 다릅니다.")
    else:
        groups = defaultdict(list)
        for p in valid.products:
            groups[p["category"]].append(p["product_id"])
        fixed = [
            pid
            for cat in sorted(groups)
            for pid in sorted(groups[cat], key=lambda x: digest("42:" + x))[:2]
        ]
    dump(
        destination / "validation_fixed.json",
        {
            "product_ids": fixed,
            "scope": "COMMON_TRAIN_INTERNAL_VALIDATION",
            "source_manifest_hash": train.state["manifest_hash"],
        },
    )
    records = []
    for n in (18, 100, 300, 1000, 4200):
        src = old / f"train_{n}.json"
        if src.exists():
            ids = json.loads(src.read_text())["product_ids"]
            reuse = True
        else:
            base = (
                json.loads((old / "train_1000.json").read_text())["product_ids"]
                if (old / "train_1000.json").exists()
                else sorted(train_ids, key=lambda x: digest("42:" + x))
            )
            ids = base[:n]
            reuse = False
        if n > len(train_ids):
            records.append(
                {
                    "requested_products": n,
                    "status": "BLOCKED_BY_FIXED_INTERNAL_HOLDOUT",
                    "available_train_products": len(train_ids),
                    "reason": "공통Train4200 중 독립 내부검증 제품을 제외하면4200개를 모두 학습할 수 없음",
                }
            )
            continue
        if (
            len(ids) != n
            or len(set(ids)) != n
            or not set(ids) <= train_ids
            or set(ids) & set(fixed)
        ):
            raise ValueError(f"{n}제품 subset/독립 Validation 검증 실패")
        dump(
            destination / f"train_{n}.json",
            {"product_ids": ids, "source_manifest_hash": train.state["manifest_hash"]},
        )
        records.append(
            {
                "requested_products": n,
                "status": "PLAN_ONLY_PENDING_APPROVAL",
                "reused_existing_selection": reuse,
                "hash": digest(ids),
                "validation_hash": digest(fixed),
                "validation_products": len(fixed),
            }
        )
    result = {
        "approval": approval_status(master, approval),
        "structural_audit": inspect_master(master),
        "prepared_manifest_hash": train.state["manifest_hash"],
        "train_products": len(train_ids),
        "internal_validation_pool": len(valid_ids),
        "fixed_validation_products": len(fixed),
        "fixed_validation_hash": digest(fixed),
        "cohorts": records,
        "images_loaded": 0,
    }
    dump(destination / "scaling_plan_private.json", result)
    return result


def main():
    """작은 메타데이터만 읽으며 본 학습은 실행하지 않습니다."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", default="artifacts/spatial/scn/common30k_train_448")
    p.add_argument("--manifest", default="manifests/common30k_v1/master_manifest.csv")
    p.add_argument("--approval")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    folder = output(a.output)
    if folder.exists():
        p.error("기존 계획을 덮지 않습니다.")
    folder.mkdir()
    plan(a.prepared, a.manifest, folder, a.approval)


if __name__ == "__main__":
    main()
