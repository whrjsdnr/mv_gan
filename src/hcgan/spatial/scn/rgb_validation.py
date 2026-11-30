"""RGB 전용 사전학습의 독립 제품 평가입니다. 생성/정답 합성이나 Test 데이터 로딩은 하지 않습니다."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from hcgan.common import digest, dump, guard, output, setup, sha

from .data import SpatialDataset
from .diagnose import average_precision
from .rgb_metrics import PixelMetrics
from .stage1 import Stage1MVSCN, stage1_restore


def metrics(scores, targets):
    """고정0.5 임계값과 동점 처리 AP를 사용합니다. 양성 없는 집합의 AP는None입니다."""
    if not scores:
        return {
            "known_views": 0,
            "auprc": None,
            "iou": None,
            "dice": None,
            "precision": None,
            "recall": None,
        }
    p = np.concatenate(scores)
    gt = np.concatenate(targets).astype(bool)
    pred = p > 0.5
    tp, fp, fn = int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())
    return {
        "known_views": len(scores),
        "valid_pixels": int(gt.size),
        "positive_pixels": int(gt.sum()),
        "positive_fraction": float(gt.mean()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "iou": tp / max(1, tp + fp + fn),
        "dice": 2 * tp / max(1, 2 * tp + fp + fn),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "auprc": average_precision(p, gt),
    }


def evaluate(model, data, condition="original"):
    """제거는추론시0입력만, 교체는같은품목의다른실제제품을사용합니다. 정답은바꾸지않습니다."""
    model.eval()
    aggregate = PixelMetrics()
    groups = defaultdict(PixelMetrics)
    unknown = 0
    rows = []
    with torch.no_grad():
        for i, product in enumerate(data.products):
            guard()
            frames = list(data.iter_views(i, with_prior=False))
            donor = None
            if condition == "replace_same_category":
                donor = next(
                    (
                        j
                        for j, p in enumerate(data.products)
                        if j != i and p["category"] == product["category"]
                    ),
                    None,
                )
                if donor is None:
                    raise ValueError("동일 품목의 독립 공여 제품이 없습니다.")
                replacement = list(data.iter_views(donor, with_prior=False))
            inputs = []
            for k, f in enumerate(frames):
                image = f["image"]
                if condition == "remove_rgb":
                    image = torch.zeros_like(image)
                elif condition == "replace_same_category":
                    image = replacement[k]["image"]
                inputs.append({"image": image})
            result = model(iter(inputs))
            for pred, label in zip(result["views"], frames):
                if not label["mask_valid"]:
                    unknown += 1
                    continue
                prob = pred["mask_logits"].sigmoid()[0, 0].numpy().astype(np.float32).ravel()
                target = label["mask"][0, 0].numpy().astype(bool).ravel()
                ratio = float(target.mean())
                size = (
                    "empty"
                    if not target.any()
                    else "small"
                    if ratio < 0.001
                    else "medium"
                    if ratio < 0.01
                    else "large"
                )
                aggregate.update(prob, target)
                for group in (
                    "category:" + product["category"],
                    "size:" + size,
                    "view:" + label["row"]["view"],
                ):
                    groups[group].update(prob, target)
                rows.append(
                    {
                        "product_id": product["product_id"],
                        "view": label["row"]["view"],
                        "donor_product_id": data.products[donor]["product_id"]
                        if donor is not None
                        else None,
                        "gt_pixels": int(target.sum()),
                        "size_bin": size,
                    }
                )
    return {
        "aggregate": aggregate.result(),
        "groups": {k: v.result() for k, v in groups.items()},
        "unknown_views": unknown,
        "products": len(data),
        "rows": rows,
        "roi_clamp": False,
        "threshold": 0.5,
    }


def validate(checkpoint, prepared, folder):
    """학습 제품과 겹치지 않는 고정 내부Validation을 평가하고Train 격차를 함께 기록합니다."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = ck["config"]["model"]
    if config.get("roi_input", True) or config.get("coordinate_input", True):
        raise ValueError("엄격한RGB3채널checkpoint만평가합니다.기존ROI/XY모델과분리하세요.")
    from .stage1 import stage1_fingerprints

    expected = stage1_fingerprints(ck["config"], prepared)
    for key in ("manifest_hash", "database_hash", "taxonomy_hash"):
        if ck["provenance"][key] != expected[key]:
            raise ValueError(f"checkpoint 데이터 버전 불일치:{key}")
    model = Stage1MVSCN(**config)
    stage1_restore(checkpoint, model)
    train = SpatialDataset(prepared, "train", roi_policy="none")
    val = SpatialDataset(prepared, "internal_validation", roi_policy="none")
    if ck["config"].get("train_subset"):
        ids = set(json.loads(Path(ck["config"]["train_subset"]).read_text())["product_ids"])
        train.products = [p for p in train.products if p["product_id"] in ids]
    if ck["config"].get("overfit_product_id"):
        train.products = [
            p for p in train.products if p["product_id"] == ck["config"]["overfit_product_id"]
        ]
    if ck["config"].get("eval_subset"):
        fixed = set(json.loads(Path(ck["config"]["eval_subset"]).read_text())["product_ids"])
        if not fixed <= {p["product_id"] for p in val.products}:
            raise ValueError("고정 Validation 버전 불일치")
        val.products = [p for p in val.products if p["product_id"] in fixed]
    intersection = {p["product_id"] for p in train.products} & {
        p["product_id"] for p in val.products
    }
    if intersection:
        raise ValueError("독립제품평가누수")
    result = {
        "checkpoint_sha256": sha(checkpoint),
        "manifest_hash": train.state["manifest_hash"],
        "scope": train.state["scope"],
        "task": "OBSERVED_RGB_SEGMENTATION_NOT_CONDITIONAL_GENERATION",
        "product_intersection": sorted(intersection),
        "selection_policy": "P1_PREDECLARED_NOT_BEST_ON_VALIDATION",
        "train": evaluate(model, train),
        "validation": {
            c: evaluate(model, val, c) for c in ("original", "remove_rgb", "replace_same_category")
        },
    }
    result["split_hashes"] = {
        "train": digest([p["product_id"] for p in train.products]),
        "validation": digest([p["product_id"] for p in val.products]),
    }
    a = result["train"]["aggregate"]
    b = result["validation"]["original"]["aggregate"]
    result["train_validation_gap"] = {
        k: a[k] - b[k]
        for k in ("iou", "dice", "auprc", "precision", "recall")
        if a[k] is not None and b[k] is not None
    }
    dump(folder / "independent_validation_private.json", result)
    return result


def main():
    """명시한실제checkpoint만평가하며Mock대체를하지않습니다."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--prepared", default="artifacts/spatial/scn/fixture_448_v2")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    setup(42, 2)
    folder = output(a.output)
    if folder.exists():
        p.error("기존평가를덮지않습니다.")
    folder.mkdir()
    validate(a.checkpoint, a.prepared, folder)


if __name__ == "__main__":
    main()
