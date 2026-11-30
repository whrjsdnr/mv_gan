"""RGB 외형 의존성 감사: 같은 checkpoint·데이터·threshold로 입력 조작 실험을 비교합니다.

Zero/Mean/Shuffle/교체/Blur/View shuffle을 적용해 AUPRC·IoU·Recall 변화를 측정합니다.
분포 밖 입력(Zero 등)의 단일 결과를 인과 근거로 쓰지 않고, 여러 조작의 일관된 패턴으로 판단합니다.
Gradient 존재와 실제 특징 의존은 구분합니다.
"""

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hcgan.common import dump, guard, output

from .data import SpatialDataset
from .diagnose import average_precision
from .model import MVSCN
from .stage1 import Stage1MVSCN

CONDITIONS = [
    "original",
    "zero",
    "mean",
    "spatial_shuffle",
    "product_shuffle",
    "cross_category",
    "gaussian_blur",
    "view_shuffle",
]


def load_any_model(checkpoint, prepared):
    """checkpoint의 stage에 맞는 모델을 복구합니다."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if ck.get("stage") == 1:
        from .stage1 import stage1_restore

        model = Stage1MVSCN(**ck["config"]["model"])
        stage1_restore(checkpoint, model)
    else:
        from .training import restore

        model = MVSCN(**ck["config"]["model"])
        restore(checkpoint, model, c=ck["config"], prepared=prepared)
    return model, ck


def dataset_mean_image(dataset, samples=4):
    """split 앞쪽 제품의 채널 평균을 구합니다. Mean 조건의 상수 이미지입니다."""
    total = None
    count = 0
    for i in range(min(samples, len(dataset))):
        for frame in dataset.iter_views(i, with_prior=False):
            m = frame["image"].mean(dim=(2, 3), keepdim=True)
            total = m if total is None else total + m
            count += 1
    return (total / max(1, count)).clamp(0, 1)


def spatial_shuffle(image, patch=32, seed=0):
    """32×32 patch를 섞어 전역 배치를 파괴합니다. 국소 질감은 남깁니다."""
    _b, _c, h, _w = image.shape
    g = torch.Generator().manual_seed(seed)
    grid = h // patch
    out = image.clone()
    order = torch.randperm(grid * grid, generator=g)
    for dst, src in enumerate(order):
        dy, dx = divmod(dst, grid)
        sy, sx = divmod(int(src), grid)
        out[
            :,
            :,
            dy * patch : (dy + 1) * patch,
            dx * patch : (dx + 1) * patch,
        ] = image[:, :, sy * patch : (sy + 1) * patch, sx * patch : (sx + 1) * patch]
    return out


def gaussian_blur(image, sigma=8.0):
    """강한 blur로 질감·불량 외형을 지우고 배치·색만 남깁니다."""
    k = int(sigma * 4) | 1
    x = torch.arange(k) - k // 2
    g = torch.exp(-(x.float() ** 2) / (2 * sigma**2))
    g = (g / g.sum()).to(image.dtype)
    c = image.shape[1]
    weight = g.view(1, 1, 1, k).expand(c, 1, 1, k)
    image = F.conv2d(F.pad(image, (k // 2, k // 2, 0, 0), mode="reflect"), weight, groups=c)
    weight = g.view(1, 1, k, 1).expand(c, 1, k, 1)
    return F.conv2d(F.pad(image, (0, 0, k // 2, k // 2), mode="reflect"), weight, groups=c)


def donor_indices(dataset):
    """product_shuffle/cross_category의 공여 제품을 결정론적으로 고릅니다."""
    shuffle = {}
    cross = {}
    products = dataset.products
    for i, p in enumerate(products):
        shuffle[i] = (i + 1) % len(products)
        cross[i] = next((j for j, q in enumerate(products) if q["category"] != p["category"]), None)
    return shuffle, cross


def audit_condition(
    model, dataset, condition, device, mean_image, donors, max_products=None, stage1=False
):
    """한 입력 조건으로 split을 평가합니다. target/열 순서는 조건과 무관하게 고정합니다."""
    shuffle_donor, cross_donor = donors
    model.eval()
    tp = fp = fn = 0
    scores = []
    targets = []
    products = 0
    view_order = [3, 1, 4, 0, 2]
    with torch.no_grad():
        for i, product in enumerate(dataset.products):
            if max_products is not None and products >= max_products:
                break
            guard()
            frames = list(dataset.iter_views(i, with_prior=False))
            if condition == "view_shuffle":
                frames = [frames[j] for j in view_order]
            donor = None
            if condition == "product_shuffle":
                donor = shuffle_donor[i]
            elif condition == "cross_category":
                donor = cross_donor[i]
            if donor is not None:
                donor_frames = list(dataset.iter_views(donor, with_prior=False))
                by_view = {f["row"]["view"]: f for f in donor_frames}
                frames = [{**f, "image": by_view[f["row"]["view"]]["image"]} for f in frames]
            labels = []
            inputs = []
            for f in frames:
                image = f["image"]
                if condition == "zero":
                    image = torch.zeros_like(image)
                elif condition == "mean":
                    image = mean_image.expand_as(image).clone()
                elif condition == "spatial_shuffle":
                    image = spatial_shuffle(image, seed=hash(product["product_id"]) % 1000)
                elif condition == "gaussian_blur":
                    image = gaussian_blur(image)
                labels.append(f)
                inputs.append(
                    {
                        "image": image.to(device),
                        "roi": f["roi"].to(device),
                        "heat": f["heat"].to(device),
                    }
                )
            if stage1:
                result = model(iter([{"image": v["image"], "roi": v["roi"]} for v in inputs]))
            else:
                category = torch.tensor([product["category_id"]], device=device)
                result = model(iter(inputs), category)
            products += 1
            for pred, label in zip(result["views"], labels):
                if not label["mask_valid"]:
                    continue
                prob = torch.sigmoid(pred["mask_logits"])[0, 0].cpu().numpy()
                target = label["mask"][0, 0].numpy().astype(bool)
                pred_bin = prob > 0.5
                tp += int((pred_bin & target).sum())
                fp += int((pred_bin & ~target).sum())
                fn += int((~pred_bin & target).sum())
                scores.append(prob.astype(np.float16).ravel())
                targets.append(target.ravel())
    total = tp + fp + fn
    return {
        "iou": tp / max(1, total),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "auprc": average_precision(np.concatenate(scores), np.concatenate(targets))
        if scores
        else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "products": products,
    }


def rgb_dependency_audit(
    checkpoint, prepared, destination, split="internal_validation", max_products=None, device="cpu"
):
    """8종 입력 조건을 같은 모델·데이터·threshold(0.5)로 비교합니다."""
    model, ck = load_any_model(checkpoint, prepared)
    model.to(device)
    dataset = SpatialDataset(prepared, split)
    stage1 = ck.get("stage") == 1
    mean_image = dataset_mean_image(dataset)
    donors = donor_indices(dataset)
    started = time.monotonic()
    results = {}
    for condition in CONDITIONS:
        guard()
        results[condition] = audit_condition(
            model, dataset, condition, device, mean_image, donors, max_products, stage1
        )
    base = results["original"]
    deltas = {
        name: {
            "d_iou": r["iou"] - base["iou"],
            "d_recall": r["recall"] - base["recall"],
            "d_auprc": (r["auprc"] or 0) - (base["auprc"] or 0),
        }
        for name, r in results.items()
    }
    report = {
        "checkpoint": str(checkpoint),
        "global_step": ck["global_step"],
        "stage": 1 if stage1 else "observed_mvscn",
        "split": split,
        "threshold": 0.5,
        "conditions": results,
        "deltas_vs_original": deltas,
        "interpretation_note": "Zero 등 분포 밖 입력의 단일 결과를 인과 근거로 쓰지 않고 조작 간 패턴으로 판단합니다.",
        "seconds": time.monotonic() - started,
    }
    dump(output(Path(destination) / "state.json"), report)
    return report
