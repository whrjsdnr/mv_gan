"""기존 Stage1 가중치를 변경하지 않는 재평가/메모리 진단입니다. Test를 로딩하지 않습니다."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from hcgan.common import dump, guard, output, setup, sha

from .data import SpatialDataset
from .rgb_metrics import PixelMetrics
from .stage1 import Stage1MVSCN, evaluate_stage1, forward_stage1, stage1_restore
from .training import MemoryMonitor

RUNS = [
    "stage1_p0_encoder_decoder",
    "stage1_p1_view_embedding",
    "stage1_p2_cross_view_fusion",
    "stage1_p3_highres_skip",
    "stage1_gate_single_image",
    "stage1_gate_single_product",
    "stage1_scale_100",
    "stage1_scale_300",
    "stage1_scale_1000",
]
THRESHOLDS = np.arange(1, 100, dtype=np.float64) / 100


class Distribution:
    """logit의 실제모멘트/범위와 고정4096구간 분포를 작은 메모리로 기록합니다."""

    def __init__(self):
        self.n = 0
        self.sum = 0.0
        self.square = 0.0
        self.low = None
        self.high = None
        self.edges = np.linspace(-20, 20, 4097)
        self.counts = np.zeros(4096, np.int64)
        self.under = 0
        self.over = 0

    def update(self, z):
        z = np.asarray(z, dtype=np.float64).ravel()
        if not z.size:
            return
        self.n += z.size
        self.sum += float(z.sum())
        self.square += float((z * z).sum())
        self.low = float(z.min()) if self.low is None else min(self.low, float(z.min()))
        self.high = float(z.max()) if self.high is None else max(self.high, float(z.max()))
        self.under += int((z < self.edges[0]).sum())
        self.over += int((z > self.edges[-1]).sum())
        self.counts += np.histogram(z, bins=self.edges)[0]

    def result(self):
        return {
            "count": self.n,
            "mean": self.sum / max(1, self.n),
            "std": float(
                np.sqrt(max(0, self.square / max(1, self.n) - (self.sum / max(1, self.n)) ** 2))
            ),
            "min": self.low,
            "max": self.high,
            "histogram_range": [-20, 20],
            "histogram_counts": self.counts.tolist(),
            "underflow": self.under,
            "overflow": self.over,
        }


class Sweep(PixelMetrics):
    """99개 임계값 TP/FP는 정확히 계산하고 AP만65536구간으로 근사합니다."""

    def __init__(self):
        super().__init__()
        self.positive_threshold = np.zeros(100, np.int64)
        self.negative_threshold = np.zeros(100, np.int64)
        self.positive_logits = Distribution()
        self.negative_logits = Distribution()

    def update(self, prob, target, logits=None):
        super().update(prob, target)
        p = np.asarray(prob).ravel()
        y = np.asarray(target, dtype=bool).ravel()
        bucket = np.searchsorted(THRESHOLDS, p, side="left")
        self.positive_threshold += np.bincount(bucket[y], minlength=100)
        self.negative_threshold += np.bincount(bucket[~y], minlength=100)
        if logits is not None:
            z = np.asarray(logits).ravel()
            self.positive_logits.update(z[y])
            self.negative_logits.update(z[~y])

    def result(self):
        base = super().result()
        tp = np.cumsum(self.positive_threshold[::-1])[::-1][1:]
        fp = np.cumsum(self.negative_threshold[::-1])[::-1][1:]
        fn = base["positive_pixels"] - tp
        rows = [
            {
                "threshold": float(t),
                "tp": int(a),
                "fp": int(b),
                "fn": int(c),
                "iou": float(a / max(1, a + b + c)),
                "dice": float(2 * a / max(1, 2 * a + b + c)),
                "precision": float(a / max(1, a + b)),
                "recall": float(a / max(1, a + c)),
            }
            for t, a, b, c in zip(THRESHOLDS, tp, fp, fn)
        ]

        def probability_distribution(counts):
            n = int(counts.sum())
            cumulative = np.cumsum(counts)
            q = {
                str(q): float(
                    (np.searchsorted(cumulative, max(1, n * q / 100), side="left") + 0.5)
                    / self.bins
                )
                if n
                else None
                for q in [1, 5, 25, 50, 75, 95, 99]
            }
            return {"count": n, "quantiles_histogram_midpoint": q}

        cumulative_tp = np.cumsum(self.positive[::-1])
        all_count = np.cumsum((self.positive + self.negative)[::-1])
        keep = all_count > 0
        precision = cumulative_tp[keep] / all_count[keep]
        recall = cumulative_tp[keep] / max(1, base["positive_pixels"])
        take = np.unique(
            np.linspace(0, max(0, len(precision) - 1), min(1024, len(precision))).astype(int)
        )
        return {
            **base,
            "predicted_positive_fraction": (self.tp + self.fp) / max(1, base["valid_pixels"]),
            "sweep": rows,
            "best_iou": max(rows, key=lambda x: x["iou"]),
            "best_dice": max(rows, key=lambda x: x["dice"]),
            "pr_curve": {"precision": precision[take].tolist(), "recall": recall[take].tolist()},
            "positive_logits": self.positive_logits.result(),
            "negative_logits": self.negative_logits.result(),
            "positive_probability": probability_distribution(self.positive),
            "negative_probability": probability_distribution(self.negative),
            "threshold_method": "EXACT_SEARCHSORTED_FLOAT32_PROBABILITY",
            "selection_warning": "THRESHOLD_CHOSEN_ON_SAME_EVALUATION_SET_NOT_INDEPENDENT_TEST",
        }


def load(checkpoint):
    """로컬 기존Stage1만 strict load하며 파라미터를 갱신하지 않습니다."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = Stage1MVSCN(**ck["config"]["model"])
    stage1_restore(checkpoint, model)
    return model.eval(), ck


def evaluation_data(ck, phase="validation"):
    """원래 고정Validation60과 단일 제품 지도 대상을 복원합니다."""
    c = ck["config"]
    scaled = bool(c.get("train_subset"))
    prepared = Path(
        "artifacts/spatial/scn/common30k_train_448"
        if scaled
        else "artifacts/spatial/scn/fixture_448_v2"
    )
    if phase not in ("train", "validation"):
        raise ValueError(f"Unsupported phase: {phase}")

    is_train = phase == "train" or bool(c.get("overfit_product_id"))
    split = "train" if is_train else "internal_validation"
    data = SpatialDataset(
        prepared, split, roi_policy=c.get("roi_policy", "legacy")
    )

    subset_key = "train_subset" if is_train else "eval_subset"

    if c.get(subset_key) and not c.get("overfit_product_id"):
        ids = set(json.loads(Path(c[subset_key]).read_text())["product_ids"])
        if not ids <= {p["product_id"] for p in data.products}:
            raise ValueError(f"Subset mismatch: {subset_key}")
        data.products = [p for p in data.products if p["product_id"] in ids]

        if len(data.products) != len(ids):
            raise ValueError("Unexpected subset size")
    if c.get("overfit_product_id"):
        data.products = [p for p in data.products if p["product_id"] == c["overfit_product_id"]]
    from .stage1 import stage1_fingerprints

    actual = stage1_fingerprints(c, prepared)
    for key in ["manifest_hash", "database_hash", "taxonomy_hash"]:
        if actual[key] != ck["provenance"][key]:
            raise ValueError(f"데이터버전불일치:{key}")
    return data, c.get("overfit_view")


def evaluate_checkpoint(path, folder, phase="validation"):
    """기존5시점forward를 보존하며 단일 이미지 평가만 별도 집계합니다."""
    started = time.monotonic()
    model, ck = load(path)
    data, selected = evaluation_data(ck, phase=phase)
    full = Sweep()
    supervised = Sweep()
    groups = {}
    records = []
    unknown = 0
    with MemoryMonitor() as monitor, torch.no_grad():
        for i, product in enumerate(data.products):
            guard(3072, 1536)
            frames = list(data.iter_views(i, with_prior=False))
            inputs = [{"image": f["image"], "roi": f["roi"]} for f in frames]
            result = model(iter(inputs))
            for pred, f in zip(result["views"], frames):
                if not f["mask_valid"]:
                    unknown += 1
                    continue
                z = pred["mask_logits"][0, 0].numpy()
                p = pred["mask_logits"].sigmoid()[0, 0].numpy()
                gt = f["mask"][0, 0].numpy().astype(bool)
                full.update(p, gt, z)
                chosen = selected is None or f["row"]["view"] == selected
                if chosen:
                    supervised.update(p, gt, z)
                    ratio = float(gt.mean())
                    size = (
                        "empty"
                        if not gt.any()
                        else "small"
                        if ratio < 0.001
                        else "medium"
                        if ratio < 0.01
                        else "large"
                    )
                    for key in ("category:" + product["category"], "size:" + size):
                        groups.setdefault(key, PixelMetrics()).update(p, gt)
                records.append(
                    {
                        "product_id": product["product_id"],
                        "view": f["row"]["view"],
                        "selected_for_task": chosen,
                        "gt_pixels": int(gt.sum()),
                        "crop": f["transform"]["crop"],
                        "mask_erased": f["transform"]["mask_erased"],
                    }
                )
    report = {
        "checkpoint_sha256": sha(path),
        "source_checkpoint": str(path),
        "global_step": ck["global_step"],
        "config": ck["config"],
        "provenance": ck["provenance"],
        "products": len(data),
        "unknown_views": unknown,
        "selected_view": selected,
        "original_all_views": full.result(),
        "supervised_task": supervised.result(),
        "groups": {k: v.result() for k, v in groups.items()},
        "views": records,
        "seconds": time.monotonic() - started,
        "peak_sampled_rss_mb": monitor.peak(),
        "evaluation_role": (
            "TRAIN_PRODUCT_DEBUG"
            if ck["config"].get("overfit_product_id")
            else "TRAIN_SUBSET"
            if phase == "train"
            else "INTERNAL_VALIDATION"
        ),
        "test_used": False,
        "roi_clamp": False,
    }
    summary = report["supervised_task"]
    print(json.dumps({"iou_05": summary["iou"], "dice_05": summary["dice"], "auprc": summary["auprc"], "best_iou": summary["best_iou"], "best_dice": summary["best_dice"]}), flush=True)
    dump(folder / "review_private.json", report)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    s = report["supervised_task"]
    curve = s["pr_curve"]
    axes[0].plot(curve["recall"], curve["precision"])
    axes[0].set(xlabel="Recall", ylabel="Precision", ylim=(0, 1), xlim=(0, 1))
    axes[1].plot([x["threshold"] for x in s["sweep"]], [x["iou"] for x in s["sweep"]], label="IoU")
    axes[1].plot(
        [x["threshold"] for x in s["sweep"]], [x["dice"] for x in s["sweep"]], label="Dice"
    )
    axes[1].legend()
    fig.suptitle(path.parent.name + " / " + path.name + " | " + report["evaluation_role"])
    fig.tight_layout()
    fig.savefig(folder / "pr_threshold.png")
    plt.close(fig)
    return report


def live_validation(model, data, device, limit, product_ids=None):
    """학습 중에도 리뷰와 같은 Sweep으로 0.5 지표와 최적 임계값을 함께 계산합니다."""
    from .stage1 import forward_stage1

    was_training = model.training
    model.eval()
    metric = Sweep()
    try:
        with torch.no_grad():
            count = 0
            for i, product in enumerate(data.products):
                if product_ids is not None and product["product_id"] not in product_ids:
                    continue
                if count >= limit:
                    break
                result, labels, _, _ = forward_stage1(model, data, i, device)
                for pred, label in zip(result["views"], labels):
                    if label["mask_valid"]:
                        z = pred["mask_logits"].detach().cpu().numpy().reshape(-1)
                        target = label["mask"].detach().cpu().numpy().reshape(-1) > 0
                        metric.update(torch.from_numpy(z).sigmoid().numpy(), target, z)
                count += 1
        value = metric.result()
        return {"auprc": value["auprc"], "iou_05": value["iou"], "dice_05": value["dice"], "best_iou": value["best_iou"], "best_dice": value["best_dice"]}
    finally:
        model.train(was_training)


def review_all(destination, skip_existing=False, checkpoint=None):
    """best/final을 순차 평가하고 checkpoint마다 작은 진행JSON을 저장합니다."""
    records = []
    if skip_existing and not checkpoint:
        existing = next(destination.glob("*/review_private.json"), None)
        if existing:
            prior = json.loads(existing.read_text())
            source = prior.get("source_checkpoint")
            if source:
                checkpoint = str(Path(source).parent)
    paths = ([Path(checkpoint)] if checkpoint else [Path("runs/spatial") / run / name for run in RUNS for name in ("checkpoint_best.pt", "checkpoint.pt")])
    if checkpoint and Path(checkpoint).is_dir():
        paths = sorted(Path(checkpoint).glob("checkpoint*.pt"))
    for path in paths:
        if True:
            run, name = path.parent.name, path.name
            if not path.exists():
                records.append({"run": run, "kind": name, "status": "MISSING"})
                continue
            folder = destination / run / Path(name).stem if not checkpoint else destination / Path(name).stem
            if name == "checkpoint_best.pt" and (destination / "best").exists() and checkpoint:
                folder = destination / "best"
            if skip_existing and name == "checkpoint.pt":
                step = torch.load(path, map_location="cpu", weights_only=False)["global_step"]
                if (destination / f"checkpoint_{step:06}").exists():
                    print("SKIPPED_EXISTING_STEP", step, flush=True)
                    continue
            if skip_existing and name == "checkpoint.pt" and not folder.exists():
                matching = next((p.parent for p in destination.glob("*/review_private.json") if json.loads(p.read_text()).get("checkpoint_sha256") == sha(path)), None)
                if matching is not None:
                    folder = matching
            if folder.exists():
                if skip_existing:
                    print("SKIPPED_EXISTING", folder, flush=True)
                    continue
                raise ValueError(f"refusing to overwrite existing diagnostics: {folder}; use --force")
            folder.mkdir(parents=True)
            print("REVIEW", run, name, flush=True)
            r = evaluate_checkpoint(path, folder)
            s = r["supervised_task"]
            records.append(
                {
                    "run": run,
                    "kind": name,
                    "step": r["global_step"],
                    "iou_05": s["iou"],
                    "dice_05": s["dice"],
                    "auprc": s["auprc"],
                    "best_iou": s["best_iou"],
                    "best_dice": s["best_dice"],
                    "positive_fraction": s["positive_fraction"],
                    "predicted_positive_fraction": s["predicted_positive_fraction"],
                    "valid_pixels": s["valid_pixels"],
                    "products": r["products"],
                    "selected_view": r["selected_view"],
                }
            )
            dump(destination / "summary_private.json", records)
    return records


def profile(checkpoint, folder, phase):
    """학습 그래프와 검증 버퍼를 별도 프로세스에서 측정합니다. 가중치는 갱신하지 않습니다."""
    model, ck = load(checkpoint)
    c = ck["config"]
    data, _ = evaluation_data(ck)
    start = time.monotonic()
    with MemoryMonitor() as monitor:
        if phase == "validation":
            result = evaluate_stage1(model, data, max_products=len(data))
        else:
            prepared = Path(
                "artifacts/spatial/scn/common30k_train_448"
                if c.get("train_subset")
                else "artifacts/spatial/scn/fixture_448_v2"
            )
            data = SpatialDataset(prepared, "train")
            if c.get("train_subset"):
                ids = set(json.loads(Path(c["train_subset"]).read_text())["product_ids"])
                data.products = [p for p in data.products if p["product_id"] in ids]
            model.train()
            model.zero_grad(set_to_none=True)
            output_, labels, _, _ = forward_stage1(model, data, 0, "cpu")
            from .stage1 import stage1_losses

            value, _ = stage1_losses(output_, labels, c["loss_weights"], c.get("loss_options"))
            value.backward()
            result = {
                "loss": float(value.detach()),
                "optimizer_step": False,
                "product_id": data.products[0]["product_id"],
            }
        guard(3072, 1536)
    report = {
        "phase": phase,
        "seconds": time.monotonic() - start,
        "peak_rss_mb": monitor.peak(),
        "result": result,
        "checkpoint_sha256": sha(checkpoint),
    }
    dump(folder / "memory_private.json", report)
    return report


def visits(folder):
    """옛 로그에 ID가 없으면 실측으로 주장하지 않고 sampler 재구성과 이론 평균을 구분합니다."""
    from collections import Counter

    from .training import schedule_index

    records = []
    for n in (100, 300, 1000):
        path = Path("runs/spatial") / f"stage1_scale_{n}"
        c = json.loads(json.dumps(__import__("yaml").safe_load((path / "config.yaml").read_text())))
        data = SpatialDataset("artifacts/spatial/scn/common30k_train_448", "train")
        ids = set(json.loads(Path(c["train_subset"]).read_text())["product_ids"])
        data.products = [p for p in data.products if p["product_id"] in ids]
        logs = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
        recorded = all("product_id" in row for row in logs)
        visits = (
            Counter(row["product_id"] for row in logs)
            if recorded
            else Counter(
                data.products[schedule_index(data, int(row["step"]) - 1)]["product_id"]
                for row in logs
            )
        )
        records.append(
            {
                "cohort": n,
                "optimizer_steps": len(logs),
                "theoretical_mean_exposure": len(logs) / n,
                "unique_products": len(visits),
                "unique_products_measurement": "RECORDED_IDS"
                if recorded
                else "RECONSTRUCTED_NOT_HISTORICAL_ID_LOG",
                "zero_visit_products": len(ids - set(visits)),
                "visit_counts": dict(visits),
                "subset_sha256_current": sha(c["train_subset"]),
                "fixed_validation_sha256_current": sha(c["eval_subset"]),
            }
        )
    dump(folder / "visits_private.json", records)
    return records


def coupling(folder):
    """실제 C1 손실이 다른4시점 RGB에 전달되는 gradient를 측정합니다. checkpoint는 바꾸지 않습니다."""
    from .debug_losses import segmentation_loss

    path = Path("runs/spatial/stage1_gate_single_image/checkpoint.pt")
    results = []
    for use_fusion in (True, False):
        model, ck = load(path)
        model.train()
        data, _ = evaluation_data(ck)
        if not use_fusion:
            model.fusion = None
            model.join = None
        frames = list(data.iter_views(0, with_prior=False))
        images = [f["image"].detach().requires_grad_(True) for f in frames]
        records = {}
        handles = []
        gt = frames[0]["mask"]

        def stats(tensor, gt=gt):
            mask = (
                torch.nn.functional.adaptive_max_pool2d(gt, tensor.shape[-2:])
                .bool()
                .expand_as(tensor)
            )
            z = tensor.detach()
            positive = float(z[mask].abs().mean()) if mask.any() else None
            negative = float(z[~mask].abs().mean()) if (~mask).any() else None
            return {
                "shape": list(z.shape),
                "rms": float(z.square().mean().sqrt()),
                "defect_mean_abs": positive,
                "background_mean_abs": negative,
            }

        count = [0]

        def encoder_hook(module, args, value, count=count, records=records, stats=stats):
            if count[0] == 0:
                records["encoder_C1"] = [stats(x) for x in value]
            count[0] += 1

        handles.append(model.image_encoder.register_forward_hook(encoder_hook))
        if use_fusion:
            index = [0]

            def join_hook(
                module, args, value, index=index, records=records, stats=stats, model=model
            ):
                if index[0] == 0:
                    records["before_join_C1"] = stats(args[0][:, : model.feature_channels])
                    records["after_join_C1"] = stats(value)
                index[0] += 1

            handles.append(model.join.register_forward_hook(join_hook))
        with MemoryMonitor() as monitor:
            result = model(
                iter([{"image": image, "roi": f["roi"]} for image, f in zip(images, frames)])
            )
            loss = segmentation_loss(
                result["views"][0]["mask_logits"],
                gt,
                kind="weighted_bce_dice",
                pos_weight=ck["config"]["loss_options"]["mask"]["pos_weight"],
            )
            loss.backward()
            guard(3072, 1536)
        gradients = {}
        for name, param in model.named_parameters():
            if param.grad is not None:
                gradients[name.split(".")[0]] = gradients.get(name.split(".")[0], 0) + float(
                    param.grad.abs().sum()
                )
        results.append(
            {
                "fusion_enabled": use_fusion,
                "rgb_gradient_l1": [
                    float(x.grad.abs().sum()) if x.grad is not None else 0 for x in images
                ],
                "module_gradient_l1": gradients,
                "feature_statistics": records,
                "peak_rss_mb": monitor.peak(),
                "loss": float(loss.detach()),
                "optimizer_step": False,
            }
        )
        for handle in handles:
            handle.remove()
        del model, result, loss, images, frames
    dump(folder / "coupling_private.json", results)
    return results


def main():
    """한 번에 한 진단을 실행하며 기존 출력 폴더를 덮지 않습니다."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=["checkpoints", "one-checkpoint", "memory", "visits", "coupling"]
    )
    p.add_argument("--output", required=True)
    p.add_argument("--checkpoint", default="runs/spatial/stage1_scale_1000/checkpoint.pt")
    p.add_argument("--phase", choices=["train", "validation"], default="validation")
    p.add_argument("--force", action="store_true")
    p.add_argument("--skip-existing", action="store_true")
    a = p.parse_args()
    setup(42, 2)
    folder = output(a.output)
    if a.force and a.skip_existing:
        p.error("--force and --skip-existing are mutually exclusive")
    if folder.exists():
        if a.force:
            import shutil
            if folder.is_symlink() or folder.resolve() == Path.cwd().resolve() or not folder.resolve().is_relative_to(Path.cwd().resolve()):
                p.error("unsafe diagnostics output path")
            shutil.rmtree(folder)
        elif not (a.action == "checkpoints" and a.skip_existing):
            p.error(f"refusing to overwrite existing diagnostics: {folder}; use --force")
    folder.mkdir(exist_ok=True)
    if a.action == "checkpoints":
        review_all(folder, a.skip_existing, a.checkpoint if "--checkpoint" in __import__("sys").argv else None)
    elif a.action == "one-checkpoint":
        evaluate_checkpoint(Path(a.checkpoint), folder, phase=a.phase)
    elif a.action == "memory":
        profile(a.checkpoint, folder, a.phase)
    elif a.action == "coupling":
        coupling(folder)
    else:
        visits(folder)


if __name__ == "__main__":
    main()
