"""학습 실패 원인을 실제 checkpoint 추론으로 측정합니다. checkpoint를 수정하거나 덮어쓰지 않습니다.

확률/로짓 분포, 픽셀 불균형, ROI 관계, 좌표 정합, UNKNOWN 처리, 손실별 Gradient를 수치로
남깁니다. 추정이 아니라 실제 forward 결과만 기록합니다.
"""

import time
from pathlib import Path

import numpy as np
import torch

from hcgan.common import dump, guard, output

from .data import SpatialDataset
from .losses import spatial_losses
from .model import MVSCN
from .training import forward_product, restore

THRESHOLDS = [
    0.001,
    0.002,
    0.005,
    0.01,
    0.05,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    0.95,
    0.99,
]


def describe(values):
    """분포를 백분위로 요약합니다. 빈 배열이면 측정 불가를 명시합니다."""
    values = np.asarray(values, dtype=np.float64).ravel()
    if not values.size:
        return {"count": 0}
    q = np.percentile(values, [0, 1, 5, 25, 50, 75, 95, 99, 100])
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(q[0]),
        "p1": float(q[1]),
        "p5": float(q[2]),
        "p25": float(q[3]),
        "p50": float(q[4]),
        "p75": float(q[5]),
        "p95": float(q[6]),
        "p99": float(q[7]),
        "max": float(q[8]),
    }


def average_precision(scores, labels):
    """정렬 기반 Average Precision으로 AUPRC를 계산합니다. 외부 라이브러리를 쓰지 않습니다."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    positives = int(labels.sum())
    if positives == 0:
        return None
    order = np.argsort(-scores, kind="stable")
    ranked = labels[order]
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(scores) - 1]
    tp = np.cumsum(ranked)[ends]
    precision = tp / (ends + 1)
    recall = tp / positives
    return float((np.diff(np.r_[0.0, recall]) * precision).sum())


def threshold_metrics(scores, labels, thresholds=THRESHOLDS):
    """Threshold별 IoU/Dice/Precision/Recall과 픽셀 AUPRC를 계산합니다."""
    scores = np.asarray(scores)
    labels = np.asarray(labels, dtype=bool)
    rows = []
    for t in thresholds:
        pred = scores > t
        tp = int((pred & labels).sum())
        fp = int((pred & ~labels).sum())
        fn = int((~pred & labels).sum())
        rows.append(
            {
                "threshold": t,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "iou": tp / max(1, tp + fp + fn),
                "dice": 2 * tp / max(1, 2 * tp + fp + fn),
                "precision": tp / max(1, tp + fp),
                "recall": tp / max(1, tp + fn),
            }
        )
    best = max(rows, key=lambda r: r["iou"])
    return {"per_threshold": rows, "best_iou": best, "auprc": average_precision(scores, labels)}


def collect_inference(model, dataset, device="cpu", max_products=None):
    """제품별 forward 결과를 모읍니다. 픽셀 점수는 float32로 보관합니다. float16 양자화가 PR 동점을 늘리지 않게 합니다."""
    model.eval()
    views = []
    scores = []
    targets = []
    products = 0
    with torch.no_grad():
        for i, product in enumerate(dataset.products):
            if max_products is not None and products >= max_products:
                break
            guard()
            result, labels = forward_product(model, dataset, i, device)
            products += 1
            for j, (pred, label) in enumerate(zip(result["views"], labels)):
                prob = torch.sigmoid(pred["mask_logits"])[0, 0].cpu().numpy()
                logit = pred["mask_logits"][0, 0].cpu().numpy()
                target = label["mask"][0, 0].numpy().astype(bool)
                roi = label["roi"][0, 0].numpy().astype(bool)
                vis_prob = float(pred["visibility_probability"])
                row = {
                    "product_id": product["product_id"],
                    "view": label["row"]["view"],
                    "mask_valid": bool(label["mask_valid"]),
                    "visibility": float(label["visibility"]),
                    "visibility_valid": bool(label["visibility_valid"]),
                    "visibility_probability": vis_prob,
                    "native_positive": int(label["native_positive"]),
                    "mask_erased": bool(label["transform"]["mask_erased"]),
                    "crop_removed_pixels": int(label["transform"]["crop_removed_pixels"]),
                    "target_positive_448": int(target.sum()),
                    "roi_pixels": int(roi.sum()),
                    "target_outside_roi": int((target & ~roi).sum()),
                    "logit": describe(logit),
                    "prob": describe(prob),
                    "prob_mass": float(prob.sum()),
                    "spatial_valid": bool(label["spatial_valid"]),
                }
                if label["mask_valid"]:
                    row["prob_on_defect"] = describe(prob[target])
                    row["prob_on_normal"] = describe(prob[~target])
                    row["prob_inside_roi"] = describe(prob[roi])
                    row["prob_outside_roi"] = describe(prob[~roi])
                    if target.any():
                        weight = prob * target
                        total = float(weight.sum())
                        if total > 0:
                            ys, xs = np.nonzero(target)
                            gy, gx = ys.mean(), xs.mean()
                            py = float((weight * np.arange(448)[:, None]).sum() / total)
                            px = float((weight * np.arange(448)[None, :]).sum() / total)
                            row["centroid_error_px"] = float(np.hypot(px - gx, py - gy))
                            row["centroid_error_norm"] = row["centroid_error_px"] / 448
                    scores.append(prob.astype(np.float32).ravel())
                    targets.append(target.ravel())
                views.append(row)
    stacked_scores = np.concatenate(scores) if scores else np.zeros(0, np.float32)
    stacked_targets = np.concatenate(targets) if targets else np.zeros(0, bool)
    return {
        "products": products,
        "views": views,
        "scores": stacked_scores,
        "targets": stacked_targets,
    }


def data_composition(dataset):
    """split별 제품/시점/라벨 구성과 실제 불량 픽셀 비율을 측정합니다."""
    status = {"NG": 0, "OK": 0}
    categories = {}
    views_known = 0
    views_unknown = 0
    views_empty_target = 0
    erased = 0
    positive = 0
    total = 0
    for i, product in enumerate(dataset.products):
        status[product["status"]] = status.get(product["status"], 0) + 1
        categories[product["category"]] = categories.get(product["category"], 0) + 1
        for label in dataset.iter_views(i, with_prior=False):
            if label["mask_valid"]:
                views_known += 1
                m = label["mask"][0, 0].numpy().astype(bool)
                positive += int(m.sum())
                total += int(m.size)
                if not m.any():
                    views_empty_target += 1
            else:
                views_unknown += 1
            erased += int(label["transform"]["mask_erased"])
    return {
        "split": dataset.split,
        "products": len(dataset),
        "status": status,
        "categories": categories,
        "views_mask_known": views_known,
        "views_mask_unknown": views_unknown,
        "views_empty_target": views_empty_target,
        "mask_erased_views": erased,
        "defect_pixels": positive,
        "valid_pixels": total,
        "defect_pixel_ratio": positive / max(1, total),
        "neg_per_pos": (total - positive) / max(1, positive),
    }


def term_gradients(model, dataset, device="cpu", products=2, weights=None):
    """손실 항별로 따로 backward하여 공유 모듈에 가해지는 실제 Gradient 크기를 잰다."""
    model.train()
    totals = {}
    for i in range(min(products, len(dataset))):
        result, labels = forward_product(model, dataset, i, device)
        _, terms = spatial_losses(result, labels, weights or {})
        for name, value in terms.items():
            model.zero_grad(set_to_none=True)
            if float(value.detach()) == 0.0:
                continue
            value.backward(retain_graph=True)
            norms = {}
            for p_name, p in model.named_parameters():
                if p.grad is not None:
                    group = p_name.split(".")[0]
                    norms[group] = norms.get(group, 0.0) + float(p.grad.detach().abs().sum())
            totals.setdefault(name, []).append(norms)
    summary = {}
    for name, entries in totals.items():
        merged = {}
        for entry in entries:
            for group, v in entry.items():
                merged[group] = merged.get(group, 0.0) + v
        summary[name] = {k: v / len(entries) for k, v in merged.items()}
    model.zero_grad(set_to_none=True)
    return summary


def analyze_checkpoint(
    path, prepared, device="cpu", max_products=None, splits=("train", "internal_validation")
):
    """한 checkpoint의 추론 분포와 threshold sweep을 split별로 측정합니다."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = MVSCN(**ck["config"]["model"])
    restore(path, model, c=ck["config"], prepared=prepared)
    model.to(device)
    report = {
        "checkpoint": str(path),
        "global_step": ck["global_step"],
        "stop_reason": ck.get("stop_reason"),
        "config_loss_weights": ck["config"]["loss_weights"],
        "model_config": ck["config"]["model"],
        "splits": {},
    }
    for split in splits:
        dataset = SpatialDataset(prepared, split)
        collected = collect_inference(model, dataset, device, max_products)
        sweep = threshold_metrics(collected["scores"], collected["targets"])
        views = collected["views"]
        known = [v for v in views if v["mask_valid"]]
        with_defect = [v for v in known if v["target_positive_448"] > 0]
        report["splits"][split] = {
            "composition": data_composition(dataset),
            "views": views,
            "logit_all": describe([v["logit"]["mean"] for v in known]),
            "prob_all": describe([v["prob"]["mean"] for v in known]),
            "prob_on_defect_pixels": describe(
                [v["prob_on_defect"]["mean"] for v in with_defect if "prob_on_defect" in v]
            ),
            "prob_on_normal_pixels": describe(
                [v["prob_on_normal"]["mean"] for v in known if "prob_on_normal" in v]
            ),
            "prob_mass_vs_visibility": [
                [v["visibility_probability"], v["prob_mass"]] for v in views
            ],
            "centroid_error_norm": describe(
                [v["centroid_error_norm"] for v in with_defect if "centroid_error_norm" in v]
            ),
            "threshold_sweep": sweep,
        }
        del collected
    return report


def visualize_product(model, dataset, index, destination, threshold=0.5, device="cpu"):
    """실제 RGB 위에 정답(초록)과 예측 확률(빨강)을 겹쳐 저장합니다. 학습 가능성 확인용입니다."""
    import cv2

    from hcgan.data import source
    from hcgan.geometry import read

    model.eval()
    product = dataset.products[index]
    folder = output(Path(destination) / "state.json").parent
    saved = []
    with torch.no_grad():
        result, labels = forward_product(model, dataset, index, device)
    for pred, label in zip(result["views"], labels):
        row = label["row"]
        rgb = read(source(dataset.state["data_root"], row["image_path"]))
        x0, y0, x1, y1 = [row[k] for k in ["x0", "y0", "x1", "y1"]]
        crop = rgb[y0:y1, x0:x1]
        crop = cv2.resize(crop, (448, 448), interpolation=cv2.INTER_LINEAR)
        prob = torch.sigmoid(pred["mask_logits"])[0, 0].cpu().numpy()
        target = label["mask"][0, 0].numpy().astype(bool)
        overlay = crop.copy()
        overlay[target] = (0, 200, 0)
        pred_mask = prob > threshold
        overlay[pred_mask] = (0.4 * overlay[pred_mask] + 0.6 * np.array([220, 0, 0])).astype(
            np.uint8
        )
        both = target & pred_mask
        overlay[both] = (220, 200, 0)
        heat = cv2.applyColorMap((prob * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        panel = np.concatenate([crop, overlay, heat], axis=1)
        name = f"{product['product_id'].replace('/', '_')}_{row['view']}.png"
        cv2.imwrite(str(folder / name), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
        tp = int((pred_mask & target).sum())
        saved.append(
            {
                "view": row["view"],
                "file": name,
                "target_positive": int(target.sum()),
                "pred_positive": int(pred_mask.sum()),
                "tp": tp,
                "iou": tp / max(1, int((pred_mask | target).sum())),
                "prob_max": float(prob.max()),
                "prob_on_defect_mean": float(prob[target].mean()) if target.any() else None,
            }
        )
    return {"product_id": product["product_id"], "threshold": threshold, "views": saved}


def gradient_report(path, prepared, destination, device="cpu", products=3):
    """한 checkpoint에서 손실 항별 backward Gradient 크기를 잰다. 가중치 불균형의 직접 증거입니다."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = MVSCN(**ck["config"]["model"])
    restore(path, model, c=ck["config"], prepared=prepared)
    model.to(device)
    dataset = SpatialDataset(prepared, "train")
    weights = ck["config"]["loss_weights"]
    per_term = term_gradients(model, dataset, device, products, weights)
    weighted = {
        term: {group: value * weights.get(term, 0.0) for group, value in groups.items()}
        for term, groups in per_term.items()
    }
    result = {
        "checkpoint": str(path),
        "global_step": ck["global_step"],
        "loss_weights": weights,
        "unweighted_per_term": per_term,
        "weighted_per_term": weighted,
        "note": "항별 backward를 분리 측정했습니다. mask/dice 불균형은 실제값입니다.",
    }
    dump(destination, result)
    return result


def compare_checkpoints(
    paths,
    prepared,
    destination,
    device="cpu",
    max_products=None,
    splits=("train", "internal_validation"),
):
    """10/100/500 step 등 여러 checkpoint를 같은 데이터/평가 정책으로 비교합니다."""
    destination = output(Path(destination) / "state.json").parent
    reports = []
    started = time.monotonic()
    for path in paths:
        guard()
        reports.append(analyze_checkpoint(path, prepared, device, max_products, splits))
        slug = Path(path).parent.name.replace("/", "_")
        dump(
            destination / f"checkpoint_{slug}_step_{reports[-1]['global_step']:06}.json",
            reports[-1],
        )
    summary = {
        "checkpoints": [
            {
                "path": r["checkpoint"],
                "global_step": r["global_step"],
                "splits": {
                    split: {
                        "auprc": s["threshold_sweep"]["auprc"],
                        "best_iou": s["threshold_sweep"]["best_iou"],
                        "iou_at_0.5": next(
                            row
                            for row in s["threshold_sweep"]["per_threshold"]
                            if row["threshold"] == 0.5
                        ),
                        "prob_on_defect_mean": s["prob_on_defect_pixels"].get("mean"),
                        "prob_on_normal_mean": s["prob_on_normal_pixels"].get("mean"),
                        "defect_pixel_ratio": s["composition"]["defect_pixel_ratio"],
                        "centroid_error_norm_mean": s["centroid_error_norm"].get("mean"),
                    }
                    for split, s in r["splits"].items()
                },
            }
            for r in reports
        ],
        "seconds": time.monotonic() - started,
    }
    dump(destination / "state.json", summary)
    return summary


def forward_with_overrides(
    model, dataset, index, device="cpu", heat_zero=False, rgb_zero=False, category_shift=0
):
    """입력을 의도적으로 바꿔 forward합니다. 모델이 무엇에 의존하는지 보는 진단 전용입니다."""
    labels = []

    def stream():
        for frame in dataset.iter_views(index):
            kept = {k: v for k, v in frame.items() if k not in ["image", "heat", "heat_valid"]}
            kept["heat"] = frame["heat"]
            labels.append(kept)
            image = frame["image"].to(device)
            heat = frame["heat"].to(device)
            if rgb_zero:
                image = torch.zeros_like(image)
            if heat_zero:
                heat = torch.zeros_like(heat)
            yield {"image": image, "roi": frame["roi"].to(device), "heat": heat}

    cid = int(dataset.products[index]["category_id"])
    if category_shift:
        cid = (cid + category_shift) % 30
    result = model(stream(), torch.tensor([cid], device=device))
    return result, labels


def gt_spatial_concentration(dataset, max_products=None):
    """품목별 GT 64×64 빈도의 집중도를 잰다. 위치가 몰려 있으면 위치 암기가 가능합니다."""

    from hcgan.geometry import coarse

    per_category = {}
    for i, product in enumerate(dataset.products):
        if max_products is not None and i >= max_products:
            break
        guard()
        acc = per_category.setdefault(product["category"], np.zeros((64, 64), np.float64))
        for frame in dataset.iter_views(i, with_prior=False):
            if not frame["mask_valid"]:
                continue
            m = frame["mask"][0, 0].numpy().astype(bool)
            acc += coarse(m, 64).astype(np.float64)
    report = {}
    for category, acc in per_category.items():
        total = acc.sum()
        if total == 0:
            report[category] = {"positive_cells": 0}
            continue
        freq = acc / total
        flat = np.sort(freq.ravel())[::-1]
        entropy = float(-(freq[freq > 0] * np.log2(freq[freq > 0])).sum())
        report[category] = {
            "positive_cells": int((acc > 0).sum()),
            "entropy_bits": entropy,
            "uniform_entropy_bits": float(np.log2(64 * 64)),
            "top1_mass": float(flat[0]),
            "top5_mass": float(flat[:5].sum()),
            "top20_mass": float(flat[:20].sum()),
            "center_of_mass_cell": [
                float((acc * np.arange(64)[None, :]).sum() / total),
                float((acc * np.arange(64)[:, None]).sum() / total),
            ],
        }
    return report


def view_level_stats(model, dataset, device="cpu", max_products=None, overrides=None):
    """시점별 예측-GT-prior 상관과 제품별 IoU를 모읍니다."""
    model.eval()
    rows = []
    with torch.no_grad():
        for i, product in enumerate(dataset.products):
            if max_products is not None and i >= max_products:
                break
            guard()
            result, labels = forward_with_overrides(model, dataset, i, device, **(overrides or {}))
            for pred, label in zip(result["views"], labels):
                if not label["mask_valid"]:
                    continue
                prob = torch.sigmoid(pred["mask_logits"])[0, 0].cpu().numpy()
                target = label["mask"][0, 0].numpy().astype(bool)
                pred_bin = prob > 0.5
                tp = int((pred_bin & target).sum())
                fp = int((pred_bin & ~target).sum())
                fn = int((~pred_bin & target).sum())
                pooled = torch.nn.functional.adaptive_avg_pool2d(
                    torch.tensor(prob)[None, None], (64, 64)
                )[0, 0].numpy()
                gt64 = label["spatial_target"][0, 0].numpy()
                prior64 = (
                    label["heat"][0, 0].numpy() if label["heat"].shape[0] == 1 else label["heat"][0]
                )
                prior_freq = prior64[0] if prior64.ndim == 3 else prior64
                row = {
                    "product_id": product["product_id"],
                    "category": product["category"],
                    "view": label["row"]["view"],
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "target_positive": int(target.sum()),
                    "pred_positive": int(pred_bin.sum()),
                }
                if target.any() and target.sum() < target.size:
                    row["corr_pred_gt"] = float(np.corrcoef(pooled.ravel(), gt64.ravel())[0, 1])
                    row["corr_pred_prior"] = float(
                        np.corrcoef(pooled.ravel(), prior_freq.ravel())[0, 1]
                    )
                    row["corr_gt_prior"] = float(
                        np.corrcoef(gt64.ravel(), prior_freq.ravel())[0, 1]
                    )
                rows.append(row)
    return rows


def aggregate_iou(rows):
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    return {
        "iou": tp / max(1, tp + fp + fn),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "views": len(rows),
    }


def correlation_summary(rows, key):
    values = [r[key] for r in rows if key in r and np.isfinite(r[key])]
    return describe(values)


def fp_distance_analysis(model, dataset, device="cpu", max_products=None):
    """예측 FP가 GT에서 얼마나 떨어졌는지, ROI 남부인지 잰다. 과잉 예측의 공간적 성격을 봅니다."""
    import cv2

    model.eval()
    distances = []
    fp_total = 0
    fp_in_roi = 0
    with torch.no_grad():
        for i, product in enumerate(dataset.products):
            if max_products is not None and i >= max_products:
                break
            guard()
            result, labels = forward_product(model, dataset, i, device)
            for pred, label in zip(result["views"], labels):
                if not label["mask_valid"]:
                    continue
                prob = torch.sigmoid(pred["mask_logits"])[0, 0].cpu().numpy()
                target = label["mask"][0, 0].numpy().astype(bool)
                roi = label["roi"][0, 0].numpy().astype(bool)
                fp_mask = (prob > 0.5) & ~target
                if not fp_mask.any():
                    continue
                fp_total += int(fp_mask.sum())
                fp_in_roi += int((fp_mask & roi).sum())
                if target.any():
                    dist = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2, 3)
                    distances.append(dist[fp_mask])
    if distances:
        all_dist = np.concatenate(distances)
        return {
            "fp_pixels": fp_total,
            "fp_inside_roi_ratio": fp_in_roi / max(1, fp_total),
            "fp_distance_to_gt": describe(all_dist),
            "fp_within_16px_ratio": float((all_dist <= 16).mean()),
            "fp_within_64px_ratio": float((all_dist <= 64).mean()),
        }
    return {"fp_pixels": fp_total, "fp_inside_roi_ratio": fp_in_roi / max(1, fp_total)}


def position_transferability(train, valid, radius_cells=8):
    """Val GT 위치가 같은 품목 Train GT 위치의 반경 안에 있는지 봅니다. 위치 암기의 전이 가능성입니다."""

    from hcgan.geometry import coarse

    def centroids(dataset):
        points = {}
        for i, product in enumerate(dataset.products):
            for frame in dataset.iter_views(i, with_prior=False):
                if not frame["mask_valid"]:
                    continue
                m = frame["mask"][0, 0].numpy().astype(bool)
                if not m.any():
                    continue
                c64 = coarse(m, 64)
                ys, xs = np.nonzero(c64)
                points.setdefault(product["category"], []).append((xs.mean(), ys.mean()))
        return points

    train_points = centroids(train)
    covered = 0
    total = 0
    per_view = []
    for category, pts in centroids(valid).items():
        reference = train_points.get(category, [])
        for x, y in pts:
            total += 1
            near = any(np.hypot(x - rx, y - ry) <= radius_cells for rx, ry in reference)
            covered += int(near)
            per_view.append({"category": category, "covered": near})
    return {
        "val_defect_views": total,
        "covered_by_train_location": covered,
        "ratio": covered / max(1, total),
        "radius_cells": radius_cells,
        "note": "같은 품목 Train GT 중심과의 64격자 거리 기준입니다.",
    }


def overfitting_cause(checkpoint, prepared, destination, device="cpu", max_products=None):
    """Train 암기와 Validation 일반화 실패의 원인을 실측으로 구분합니다."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = MVSCN(**ck["config"]["model"])
    restore(checkpoint, model, c=ck["config"], prepared=prepared)
    model.to(device)
    train = SpatialDataset(prepared, "train")
    valid = SpatialDataset(prepared, "internal_validation")
    started = time.monotonic()
    report = {
        "checkpoint": str(checkpoint),
        "global_step": ck["global_step"],
        "loss_options": ck["config"].get("loss_options"),
        "model_config": ck["config"]["model"],
    }
    report["gt_spatial_concentration_train"] = gt_spatial_concentration(train, max_products)
    train_rows = view_level_stats(model, train, device, max_products)
    valid_rows = view_level_stats(model, valid, device)
    report["train_fit"] = {
        "aggregate": aggregate_iou(train_rows),
        "per_product": {
            pid: aggregate_iou([r for r in train_rows if r["product_id"] == pid])
            for pid in sorted({r["product_id"] for r in train_rows})
        },
        "corr_pred_gt": correlation_summary(train_rows, "corr_pred_gt"),
        "corr_pred_prior": correlation_summary(train_rows, "corr_pred_prior"),
        "corr_gt_prior": correlation_summary(train_rows, "corr_gt_prior"),
    }
    report["valid_generalization"] = {
        "aggregate": aggregate_iou(valid_rows),
        "per_product": {
            pid: aggregate_iou([r for r in valid_rows if r["product_id"] == pid])
            for pid in sorted({r["product_id"] for r in valid_rows})
        },
        "corr_pred_gt": correlation_summary(valid_rows, "corr_pred_gt"),
        "corr_pred_prior": correlation_summary(valid_rows, "corr_pred_prior"),
        "corr_gt_prior": correlation_summary(valid_rows, "corr_gt_prior"),
    }
    ablations = {}
    for name, overrides in [
        ("heat_zero", {"heat_zero": True}),
        ("rgb_zero", {"rgb_zero": True}),
        ("category_shift7", {"category_shift": 7}),
    ]:
        ablations[name] = {
            "train": aggregate_iou(view_level_stats(model, train, device, max_products, overrides)),
            "valid": aggregate_iou(view_level_stats(model, valid, device, None, overrides)),
        }
    report["input_ablation_iou"] = ablations
    report["fp_analysis_valid"] = fp_distance_analysis(model, valid, device)
    report["position_transferability"] = position_transferability(train, valid)
    report["seconds"] = time.monotonic() - started
    dump(destination, report)
    return report
