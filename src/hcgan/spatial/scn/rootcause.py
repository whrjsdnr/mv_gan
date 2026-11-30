"""기존 실험을 보존하는 CPU 실패 진단 CLI. 실제 데이터와 원본 checkpoint만 사용합니다.

실행 예: uv run python -m hcgan.spatial.scn.rootcause --help
결과는 반드시 새 폴더에 기록합니다. 본 학습을 실행하는 명령은 제공하지 않습니다.
"""

import argparse
import json
import os
import platform
import random
import signal
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from torch import nn

from hcgan.common import ROOT, dump, guard, output, resources, setup, sha

from .data import SpatialDataset
from .debug_losses import PRESETS, segmentation_loss
from .diagnose import data_composition, describe, threshold_metrics
from .model import MVSCN, ImageSpatialEncoder, SpatialConditionDecoder
from .training import MemoryMonitor, fingerprints, forward_product

EXPERIMENTS = {"E0": "pilot_448_exp01", "E1": "e1_dice5", "E2": "e2_mask_only", "E3": "e3_base16"}


def timer(fn):
    """함수의 반환값과 실제 경과 초를 함께 돌려줍니다. CPU는 추가 동기화가 필요 없습니다."""
    tick = time.perf_counter()
    value = fn()
    return value, time.perf_counter() - tick


def environment():
    """현재 자원 상태만 기록합니다. 과거 WSL 압력을 현재 측정으로 단정하지 않습니다."""
    return dict(
        resources(),
        threads=torch.get_num_threads(),
        interop=torch.get_num_interop_threads(),
        load=os.getloadavg(),
        cpu_affinity=psutil.Process().cpu_affinity(),
        logical_cpus=psutil.cpu_count(),
        swap_in=psutil.swap_memory().sin,
        swap_out=psutil.swap_memory().sout,
        pressure={k: Path("/proc/pressure", k).read_text() for k in ("cpu", "memory", "io")},
        env={
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
    )


def verify_data(checkpoint, prepared):
    """다른 데이터/ROI/prior 버전으로 checkpoint를 평가해 수치가 섞이는 것을 막습니다."""
    folder = Path(prepared)
    state = json.loads((folder / "state.json").read_text())
    actual = {
        "manifest_hash": state["manifest_hash"],
        "database_hash": sha(folder / "data.sqlite"),
        "taxonomy_hash": state["taxonomy_sha256"],
        "crop_hash": state["crop_sha256"],
        "prior_hash": sha(folder / "heatmaps/manifest.json"),
    }
    for key, value in actual.items():
        if checkpoint["provenance"].get(key) != value:
            raise ValueError(f"checkpoint와 준비 데이터의 {key}가 다릅니다.")


def load_existing(name, prepared=None):
    """신뢰하는 로컬 실험만 읽고 파라미터를 엄격히 대조합니다. 기존 파일을 수정하지 않습니다."""
    path = ROOT / "runs/spatial" / EXPERIMENTS[name] / "checkpoint.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if prepared is not None:
        verify_data(ck, prepared)
    model = MVSCN(**ck["config"]["model"])
    model.load_state_dict(ck["model"], strict=True)
    return path, ck, model


def pr_curve(scores, labels):
    """같은 점수는 묶어서 PR을 계산합니다. 동점 픽셀의 배열 순서로 AP가 바뀌지 않습니다."""
    if not len(scores):
        return {"average_precision": None, "recall": [], "precision": [], "thresholds": []}
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], labels[order].astype(np.int64)
    ends = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[ends]
    precision = tp / (ends + 1)
    recall = tp / max(1, int(y.sum()))
    ap = float((np.diff(np.r_[0.0, recall]) * precision).sum()) if y.sum() else None
    # AP는 전체 동점 그룹으로 계산하고, 그림/JSON용 곡선만 최대1024점으로 줄입니다.
    take = np.unique(np.linspace(0, len(ends) - 1, min(1024, len(ends))).astype(int))
    return {
        "average_precision": ap,
        "recall": recall[take].tolist(),
        "precision": precision[take].tolist(),
        "thresholds": s[ends[take]].tolist(),
    }


def panels(model, dataset, index, destination, name):
    """세로8항목·가로C1~C5로 RGB/GT/ROI/Prior/Logit/확률/이진/오류를 저장합니다."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with torch.no_grad():
        result, labels = forward_product(model.eval(), dataset, index, "cpu")
    frames = list(dataset.iter_views(index))
    fig, axes = plt.subplots(8, 5, figsize=(15, 23))
    names = [
        "RGB",
        "GT (UNKNOWN marked)",
        "ROI candidate",
        "Train-only prior",
        "Raw logit",
        "Probability [0,1]",
        "Prediction @0.5",
        "TP green / FP red / FN blue",
    ]
    for j, (p, l, f) in enumerate(zip(result["views"], labels, frames)):
        rgb = f["image"][0].permute(1, 2, 0).numpy()
        gt = l["mask"][0, 0].numpy().astype(bool)
        z = p["mask_logits"][0, 0].numpy()
        prob = 1 / (1 + np.exp(-np.clip(z, -80, 80)))
        pred = prob > 0.5
        overlay = rgb.copy()
        overlay[pred & gt] = [0, 1, 0]
        overlay[pred & ~gt] = [1, 0, 0]
        overlay[~pred & gt] = [0, 0, 1]
        values = [rgb, gt, l["roi"][0, 0], f["heat"][0, 0], z, prob, pred, overlay]
        for r, v in enumerate(values):
            kwargs = {"vmin": 0, "vmax": 1} if r in (1, 2, 3, 5, 6) else {}
            axes[r, j].imshow(v, cmap="magma" if r in (3, 4, 5) else "gray", **kwargs)
            axes[r, j].axis("off")
            if j == 0:
                axes[r, j].set_title(names[r], fontsize=9)
        axes[0, j].set_title(f"C{j + 1} | " + ("known" if l["mask_valid"] else "UNKNOWN"))
    fig.suptitle(
        name + " | " + dataset.products[index]["product_id"] + " | observed RGB localization"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(destination, dpi=95)
    plt.close(fig)


def checkpoint_analysis(prepared, folder, experiments=None):
    """E0~E3의 동일 내부검증6제품을 분석하고 기존 보고의2제품 결과도 별도 재현합니다."""
    data = SpatialDataset(prepared, "internal_validation")
    report = {}
    for name in experiments or EXPERIMENTS:
        guard()
        path, ck, model = load_existing(name, prepared)
        scores, targets, rows = [], [], []
        for i, product in enumerate(data.products):
            with torch.no_grad():
                result, labels = forward_product(model.eval(), data, i, "cpu")
            for pred, label in zip(result["views"], labels):
                if not label["mask_valid"]:
                    rows.append(
                        {
                            "product": product["product_id"],
                            "view": label["row"]["view"],
                            "known": False,
                        }
                    )
                    continue
                prob = pred["mask_logits"].sigmoid()[0, 0].numpy().astype(np.float32)
                gt = label["mask"][0, 0].numpy().astype(bool)
                scores.append(prob.ravel())
                targets.append(gt.ravel())
                rows.append(
                    {
                        "product": product["product_id"],
                        "view": label["row"]["view"],
                        "known": True,
                        "logits": describe(pred["mask_logits"].numpy()),
                        "positive_probability": describe(prob[gt]),
                        "negative_probability": describe(prob[~gt]),
                        "gt_pixels": int(gt.sum()),
                    }
                )
            panels(model, data, i, folder / f"{name}_product_{i:02}.png", name)
        s, y = np.concatenate(scores), np.concatenate(targets)
        curve = pr_curve(s, y)
        sweep = threshold_metrics(
            s,
            y,
            thresholds=[
                0.001,
                0.002,
                0.005,
                0.01,
                0.02,
                0.05,
                0.1,
                0.15,
                0.2,
                0.25,
                0.3,
                0.35,
                0.4,
                0.45,
                0.5,
                0.55,
                0.6,
                0.65,
                0.7,
                0.75,
                0.8,
                0.85,
                0.9,
                0.95,
            ],
        )
        sweep["auprc"] = curve["average_precision"]
        report[name] = {
            "step": ck["global_step"],
            "checkpoint_sha256": sha(path),
            "provenance": ck["provenance"],
            "config": ck["config"],
            "validation_products": len(data),
            "views": rows,
            "sweep": sweep,
            "pr": curve,
            "positive": describe(s[y]),
            "negative": describe(s[~y]),
        }
        print(name, "checkpoint analysis", sweep["best_iou"], flush=True)
        dump(folder / "checkpoints_private.json", report)
    return report


def alignment(prepared, folder):
    """실제 Train/내부검증 마스크와 좌표 정책을 순차 검사합니다. 영상만으로 물리 정합을 확정하지 않습니다."""
    from hcgan.data import source
    from hcgan.geometry import coarse, decode_mask, read, roi_candidate

    from .preprocess import transform

    reports = {}
    for split in ("train", "internal_validation"):
        data = SpatialDataset(prepared, split)
        rows = []
        for i in range(len(data)):
            for f in data.iter_views(i):
                guard()
                r, t = f["row"], f["transform"]
                rgb = read(source(data.state["data_root"], r["image_path"]))
                raw = (
                    decode_mask(read(source(data.state["data_root"], r["mask_path"]), True))
                    if r["mask_path"]
                    else None
                )
                crop = t["crop"]
                x0, y0, x1, y1 = crop
                # 파이프라인과 독립적인 nearest 인덱스로 마스크의 모든 픽셀을 비교합니다.
                equal = None
                spatial_equal = None
                if raw is not None:
                    xs = (np.arange(448) * (x1 - x0) / 448).astype(int) + x0
                    ys = (np.arange(448) * (y1 - y0) / 448).astype(int) + y0
                    equal = bool(
                        np.array_equal(raw[ys[:, None], xs[None, :]], f["mask"][0, 0].numpy())
                    )
                    spatial_equal = bool(
                        np.array_equal(
                            coarse(raw[y0:y1, x0:x1], 64), f["spatial_target"][0, 0].numpy()
                        )
                    )
                image, _, _, _ = transform(rgb, raw, roi_candidate(rgb), crop)
                m = f["mask"].bool()
                projected64 = coarse(m[0, 0].numpy(), 64)
                native64 = f["spatial_target"][0, 0].numpy().astype(bool)
                difference64 = int((projected64 != native64).sum())
                rows.append(
                    {
                        "product": r["product_id"],
                        "view": r["view"],
                        "known": bool(f["mask_valid"]),
                        "empty": bool(not m.any()),
                        "mask_pixels": int(m.sum()),
                        "outside_roi": int((m & ~f["roi"].bool()).sum()),
                        "native_spatial_vs_mask448_different_cells": difference64,
                        "native_spatial_positive_cells": int(native64.sum()),
                        "mask448_positive_cells64": int(projected64.sum()),
                        "nearest_equal": equal,
                        "spatial_equal": spatial_equal,
                        "rgb_transform_max_error": float((image - f["image"]).abs().max()),
                        "flags": t,
                    }
                )
        reports[split] = {"composition": data_composition(data), "rows": rows}
    a = SpatialDataset(prepared, "train")
    b = SpatialDataset(prepared, "internal_validation")
    reports["product_intersection"] = sorted(
        {p["product_id"] for p in a.products} & {p["product_id"] for p in b.products}
    )
    reports["prior_manifest"] = json.loads((Path(prepared) / "heatmaps/manifest.json").read_text())
    dump(folder / "alignment_private.json", reports)
    return reports


class MinimalSegmenter(nn.Module):
    """D0는 기존 Encoder/Decoder만 재사용합니다. 정답/히트맵/시점/품목 조건을 입력받지 않습니다."""

    def __init__(self, base=8):
        super().__init__()
        self.image_encoder = ImageSpatialEncoder(base, 128)
        self.decoder = SpatialConditionDecoder(self.image_encoder.widths, base)

    def forward(self, image, roi):
        features = self.image_encoder(image, roi)
        return self.decoder(features[-1], features)[0]


def select_positive(data, product_id=None):
    """실제 Train에서 지정 제품 또는 첫 불량 제품의 가장 큰 관측 마스크를 디버그 표본으로 고릅니다."""
    for i, p in enumerate(data.products):
        if product_id and p["product_id"] != product_id:
            continue
        frames = list(data.iter_views(i))
        positive = [f for f in frames if f["mask_valid"] and f["mask"].any()]
        if positive:
            return i, max(positive, key=lambda f: int(f["mask"].sum()))
    raise ValueError("실제 Train의 유효한 양성 표본이 없습니다.")


def binary_metrics(logits, mask):
    """고정0.5 임계값을 사용합니다. 과적합 표본에 맞춰 임계값을 선택하지 않습니다."""
    pred, gt = logits.detach().sigmoid() > 0.5, mask.bool()
    tp, fp, fn = int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "iou": tp / max(1, tp + fp + fn),
        "recall": tp / max(1, tp + fn),
    }


def overfit(
    prepared,
    folder,
    *,
    steps=600,
    seconds=600,
    product_id=None,
    loss="weighted_bce_dice",
    lr=0.003,
    resume=None,
):
    """D0 단일 실제 불량 영상만 반복합니다. 일반화나 정상제품 조건 생성 성능이 아닙니다.

    스텝/시간/RSS/가용 메모리 상한, signal 중단, checkpoint 재개를 제공합니다.
    """
    data = SpatialDataset(prepared, "train")
    composition = data_composition(data)
    weight = composition["neg_per_pos"]
    index, frame = select_positive(data, product_id)
    model = MinimalSegmenter()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0)
    provenance = fingerprints({"model": {"base": 8}, "loss": loss, "lr": lr}, prepared)
    config = {
        "stage": "D0",
        "steps": steps,
        "max_seconds": seconds,
        "loss": loss,
        "lr": lr,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "os": platform.platform(),
        "threads": torch.get_num_threads(),
        "product": frame["row"]["product_id"],
        "view": frame["row"]["view"],
        "pos_weight": weight,
        "task": "SINGLE_OBSERVED_RGB_OVERFIT_NOT_GENERALIZATION",
    }
    completed = 0
    if resume:
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        for key in (
            "manifest_hash",
            "database_hash",
            "taxonomy_hash",
            "prior_hash",
            "resume_compat_hash",
        ):
            if ck["provenance"][key] != provenance[key]:
                raise ValueError(f"재개 불가: {key} 변경")
        if ck["config"]["product"] != config["product"] or ck["config"]["view"] != config["view"]:
            raise ValueError("재개 표본이 다릅니다.")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng_torch"])
        np.random.set_state(ck["rng_numpy"])
        random.setstate(ck["rng_python"])
        completed = ck["global_step"]
    initial = {n: p.detach().clone() for n, p in model.named_parameters()}
    started = time.monotonic()
    rows = []
    stop = [False]
    reason = "STEP_LIMIT"
    old = {
        s: signal.signal(s, lambda *_: stop.__setitem__(0, True))
        for s in (signal.SIGINT, signal.SIGTERM)
    }

    def save():
        ck = {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "global_step": completed,
            "scheduler": None,
            "amp_scaler": None,
            "epoch": completed,
            "config": config,
            "provenance": provenance,
            "rng_torch": torch.get_rng_state(),
            "rng_numpy": np.random.get_state(),
            "rng_python": random.getstate(),
            "stop_reason": reason,
            "train_composition": composition,
        }
        torch.save(ck, folder / "checkpoint.tmp")
        (folder / "checkpoint.tmp").replace(folder / "checkpoint.pt")

    with MemoryMonitor() as monitor:
        try:
            while completed < steps:
                guard(3072, 1536)
                if stop[0] or time.monotonic() - started > seconds:
                    reason = "SIGNAL" if stop[0] else "TIME_LIMIT"
                    break
                tick = time.perf_counter()
                # 이미지 캐시를 사용하지 않고 같은 실제 제품을 매번 지연 로딩합니다.
                frame = next(
                    f
                    for f in data.iter_views(index, with_prior=False)
                    if f["row"]["view"] == config["view"]
                )
                load_seconds = time.perf_counter() - tick
                model.train()
                opt.zero_grad(set_to_none=True)
                z = model(frame["image"], frame["roi"])
                value = segmentation_loss(z, frame["mask"], kind=loss, pos_weight=weight)
                if not torch.isfinite(value):
                    raise FloatingPointError("유한하지 않은 손실")
                value.backward()
                grad = sum(
                    float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None
                )
                if not np.isfinite(grad):
                    raise FloatingPointError("유한하지 않은 gradient")
                opt.step()
                completed += 1
                if completed % 10 == 0 or completed == 1:
                    model.eval()
                    with torch.no_grad():
                        z = model(frame["image"], frame["roi"])
                    metrics = binary_metrics(z, frame["mask"])
                    row = dict(
                        step=completed,
                        loss=float(value.detach()),
                        gradient_l1=grad,
                        load_seconds=load_seconds,
                        seconds=time.perf_counter() - tick,
                        **metrics,
                        **resources(),
                    )
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                    with (folder / "metrics.jsonl").open("a") as f:
                        f.write(json.dumps(row) + "\n")
                    if metrics["iou"] >= 0.8 and metrics["recall"] >= 0.9:
                        reason = "DEBUG_TARGET_REACHED"
                        break
                if completed % 100 == 0:
                    save()
        except MemoryError:
            reason = "MEMORY_LIMIT"
        finally:
            save()
            for s, handler in old.items():
                signal.signal(s, handler)
    model.eval()
    with torch.no_grad():
        z = model(frame["image"], frame["roi"])
    metrics = binary_metrics(z, frame["mask"])
    loaded = MinimalSegmenter()
    loaded.load_state_dict(torch.load(folder / "checkpoint.pt", weights_only=False)["model"])
    loaded.eval()
    with torch.no_grad():
        restore_error = float((loaded(frame["image"], frame["roi"]) - z).abs().max())
    delta = sum(float((p.detach() - initial[n]).abs().sum()) for n, p in model.named_parameters())
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    for a, v, title in zip(
        ax,
        [
            frame["image"][0].permute(1, 2, 0),
            frame["mask"][0, 0],
            z.sigmoid()[0, 0],
            z.sigmoid()[0, 0] > 0.5,
        ],
        ["Real RGB", "GT", "Probability", "Prediction @0.5"],
    ):
        a.imshow(v.detach().numpy())
        a.set_title(title)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(folder / "D0_prediction.png")
    plt.close(fig)
    report = {
        "config": config,
        "provenance": provenance,
        "steps": completed,
        "stop_reason": reason,
        "metrics": metrics,
        "parameter_delta_l1": delta,
        "reload_max_error": restore_error,
        "peak_rss_mb": monitor.peak(),
        "seconds": time.monotonic() - started,
        "parameters": sum(p.numel() for p in model.parameters()),
        "sampled_steps": rows,
        "environment": environment(),
        "passed": metrics["iou"] >= 0.8 and metrics["recall"] >= 0.9,
    }
    dump(folder / "overfit_private.json", report)
    return report


def profile(prepared, folder):
    """동일 실제 제품의 로딩/forward/loss/backward/optimizer/저장을 분리 측정합니다."""

    from . import data as data_module
    from .losses import spatial_losses

    dataset = SpatialDataset(prepared, "train")
    index, _ = select_positive(dataset, "pcb/NG/HS/S0001")
    reports = []
    for name, threads, checkpointing, deep in [
        ("E0", 2, False, False),
        ("E0", 4, False, False),
        ("E0", 6, False, False),
        ("E0", 4, True, False),
        ("E1", 4, True, False),
        ("E2", 4, True, False),
        ("E3", 4, True, False),
        ("E0", 4, False, True),
    ]:
        setup(42, threads)
        path, ck, model = load_existing(name, prepared)
        if deep:
            conf = dict(ck["config"]["model"], deep_supervision=True)
            model = MVSCN(**conf)
            model.load_state_dict(ck["model"], strict=False)
        model.gradient_checkpointing = checkpointing
        opt = torch.optim.AdamW(model.parameters(), lr=0.0002)
        rows = []
        for repeat in range(3):
            guard()
            stages = {}
            read0 = data_module.read
            roi0 = data_module.roi_candidate
            transform0 = data_module.transform

            def measured(key, fn, stages=stages):
                def run(*a, **kw):
                    val, dt = timer(lambda: fn(*a, **kw))
                    stages[key] = stages.get(key, 0) + dt
                    return val

                return run

            data_module.read = measured("image_mask_decode", read0)
            data_module.roi_candidate = measured("roi_processing", roi0)
            data_module.transform = measured("crop_resize", transform0)
            try:
                frames, stages["load_total"] = timer(lambda: list(dataset.iter_views(index)))
            finally:
                data_module.read = read0
                data_module.roi_candidate = roi0
                data_module.transform = transform0
            model.train()
            opt.zero_grad(set_to_none=True)
            views = [{k: f[k] for k in ("image", "roi", "heat")} for f in frames]
            result, stages["forward"] = timer(
                lambda model=model, views=views: model(
                    iter(views), torch.tensor([dataset.products[index]["category_id"]])
                )
            )
            options = dict(ck["config"].get("loss_options", {}))
            if deep:
                options["deep_supervision_weight"] = 0.5
            (loss, _), stages["loss"] = timer(
                lambda result=result, frames=frames, ck=ck, options=options: spatial_losses(
                    result, frames, ck["config"]["loss_weights"], options=options
                )
            )
            _, stages["backward"] = timer(loss.backward)
            _, stages["optimizer"] = timer(opt.step)
            _, stages["checkpoint"] = timer(
                lambda model=model, opt=opt: torch.save(
                    {"model": model.state_dict(), "optimizer": opt.state_dict()},
                    folder / "profile_checkpoint.pt",
                )
            )
            _, stages["logging"] = timer(
                lambda stages=stages: dump(folder / "profile_log.json", stages)
            )
            stages["train_compute"] = sum(
                stages[k] for k in ("forward", "loss", "backward", "optimizer")
            )
            rows.append({"repeat": repeat, "timing": stages, "resources": environment()})
            print(name, threads, checkpointing, deep, stages, flush=True)
        reports.append(
            {
                "experiment": name,
                "threads": threads,
                "checkpointing": checkpointing,
                "deep_supervision": deep,
                "checkpoint_provenance": ck["provenance"],
                "source_checkpoint_sha256": sha(path),
                "rows": rows,
            }
        )
        dump(folder / "profile_private.json", reports)
        del model, opt, result, loss, frames
    return reports


def source_check(prepared, folder):
    """기준 커밋의 코드를 메모리에서만 읽어 현재 기본 구조와 비교합니다. checkout하지 않습니다."""
    import subprocess
    import types

    dataset = SpatialDataset(prepared, "train")
    index, _ = select_positive(dataset, "pcb/NG/HS/S0001")
    _, ck, current = load_existing("E0", prepared)
    raw = subprocess.check_output(
        ["git", "show", "3f1a099:src/hcgan/spatial/scn/model.py"], text=True
    )
    module = types.ModuleType("hcgan.spatial.scn._historical_readonly")
    module.__package__ = "hcgan.spatial.scn"
    exec(compile(raw, "git:3f1a099:model.py", "exec"), module.__dict__)  # noqa: S102 이 저장소의 고정 커밋만 읽습니다.
    old = module.MVSCN(**ck["config"]["model"])
    old.load_state_dict(ck["model"], strict=True)
    current.eval()
    old.eval()
    with torch.no_grad():
        a, _labels = forward_product(old, dataset, index, "cpu")
        b, _ = forward_product(current, dataset, index, "cpu")
    from .training import evaluate

    (validation, elapsed) = timer(
        lambda: evaluate(current, SpatialDataset(prepared, "internal_validation"), max_products=2)
    )
    report = {
        "max_logit_error": max(
            float((x["mask_logits"] - y["mask_logits"]).abs().max())
            for x, y in zip(a["views"], b["views"])
        ),
        "reference_git_commit": "3f1a099",
        "current_source_files": {p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
        "validation_two_products_seconds": elapsed,
        "validation": validation,
        "environment": environment(),
        "interpretation": "현재 기본 연산의 호환성 검사입니다. 저장되지 않은 과거 작업 트리의 복원은 아닙니다.",
    }
    dump(folder / "source_check_private.json", report)
    return report


def prior_check(prepared, folder):
    """Train 실제 관측만 다시 누적해 저장된 prior count와 비교합니다. 기존 배열은 수정하지 않습니다."""
    dataset = SpatialDataset(prepared, "train")
    arrays = {}
    positive_cells = 0
    excluded_cells = 0
    for i in range(len(dataset)):
        guard()
        for frame in dataset.iter_views(i, with_prior=False):
            row = frame["row"]
            key = (row["category"], row["view"])
            acc = arrays.setdefault(
                key, {k: np.zeros((64, 64), np.int64) for k in ("positive", "known", "unknown")}
            )
            roi = frame["_prior_full_roi"]
            if frame["_prior_known"]:
                positive = frame["_prior_full_positive"]
                acc["known"] += roi
                acc["positive"] += positive & roi
                positive_cells += int(positive.sum())
                excluded_cells += int((positive & ~roi).sum())
            else:
                acc["unknown"] += roi
    rows = []
    for (cat, view), acc in sorted(arrays.items()):
        path = Path(prepared) / f"heatmaps/{cat}/{view}.npz"
        with np.load(path) as saved:
            rows.append(
                {
                    "category": cat,
                    "view": view,
                    "different_cells": {
                        k: int((value != saved[k]).sum()) for k, value in acc.items()
                    },
                    "sha256": sha(path),
                }
            )
    result = {
        "train_products": len(dataset),
        "groups": rows,
        "native_coarse_positive_cells": positive_cells,
        "positive_cells_excluded_by_roi": excluded_cells,
        "counts_equal": all(not any(r["different_cells"].values()) for r in rows),
    }
    dump(folder / "prior_check_private.json", result)
    return result


def native_prior_check(prepared, folder):
    """ROI를 적용하기 전 실제 GT 위치와 저장 prior의 '관측 불량 없음' 판정을 비교합니다."""
    from hcgan.data import source
    from hcgan.geometry import coarse, decode_mask, read

    dataset = SpatialDataset(prepared, "train")
    gt = {}
    for product in dataset.products:
        guard()
        for row in dataset.rows(product["product_id"]):
            key = (row["category"], row["view"])
            acc = gt.setdefault(key, np.zeros((64, 64), bool))
            if row["mask_path"]:
                mask = decode_mask(read(source(dataset.state["data_root"], row["mask_path"]), True))
                acc |= coarse(mask, 64)
    rows = []
    for (cat, view), observed in sorted(gt.items()):
        with np.load(Path(prepared) / f"heatmaps/{cat}/{view}.npz") as z:
            missed = observed & (z["positive"] == 0)
            rows.append(
                {
                    "category": cat,
                    "view": view,
                    "observed_gt_cells": int(observed.sum()),
                    "gt_present_but_prior_zero_cells": int(missed.sum()),
                    "gt_present_but_unseen_candidates": int((missed & (z["known"] >= 5)).sum()),
                }
            )
    report = {
        "groups": rows,
        "train_products": len(dataset),
        "coordinate": "ORIGINAL_FULL_64",
        "missed_cells": sum(r["gt_present_but_prior_zero_cells"] for r in rows),
        "false_unseen_cells": sum(r["gt_present_but_unseen_candidates"] for r in rows),
    }
    dump(folder / "native_prior_check_private.json", report)
    return report


def freeze_sources(folder):
    """이번 진단에 쓰는 소스 파일을 작게 보존하여 다음 소스 해시 비교를 재현할 수 있게 합니다."""
    target = folder / "source_snapshot"
    target.mkdir()
    manifest = {}
    # 재사용 common/geometry와 모듈도 함께 보존합니다. 소스만 복사하며 데이터/가중치는 제외합니다.
    for source in (ROOT / "src/hcgan").rglob("*.py"):
        relative = source.relative_to(ROOT)
        saved = target / relative
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_bytes(source.read_bytes())
        manifest[str(relative)] = sha(source)
    for name in ("pyproject.toml", "uv.lock"):
        (target / name).write_bytes((ROOT / name).read_bytes())
        manifest[name] = sha(ROOT / name)
    dump(target / "sha256.json", manifest)


def main():
    """별도 진단 진입점으로 기존 공통CLI를 변경하지 않습니다. 출력 폴더 재사용은 차단합니다."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=[
            "checkpoints",
            "alignment",
            "profile",
            "overfit",
            "source-check",
            "prior-check",
            "native-prior-check",
        ],
    )
    p.add_argument("--experiments", nargs="+", choices=list(EXPERIMENTS))
    p.add_argument("--prepared", default="artifacts/spatial/scn/fixture_448_v2")
    p.add_argument("--output", required=True)
    p.add_argument("--config", help="선택적 진단 YAML. 명시한 CLI 인자가 우선합니다.")
    p.add_argument("--threads", type=int, choices=[2, 4, 6], default=None)
    p.add_argument("--steps", type=int)
    p.add_argument("--seconds", type=float)
    p.add_argument("--product-id", default="pcb/NG/HS/S0001")
    p.add_argument("--loss", choices=PRESETS, default=None)
    p.add_argument("--lr", type=float)
    p.add_argument("--resume")
    a = p.parse_args()
    import yaml

    cfg = yaml.safe_load(Path(a.config).read_text()) if a.config else {}
    a.threads = a.threads if a.threads is not None else cfg.get("threads", 4)
    a.steps = a.steps if a.steps is not None else cfg.get("max_steps", 600)
    a.seconds = a.seconds if a.seconds is not None else cfg.get("max_seconds", 600)
    a.lr = a.lr if a.lr is not None else cfg.get("lr", 0.003)
    a.loss = a.loss or cfg.get("loss_options", {}).get("preset", "weighted_bce_dice")
    if a.threads not in (2, 4, 6) or a.loss not in PRESETS or a.lr <= 0:
        p.error("진단 YAML의 threads/loss/lr가 올바르지 않습니다.")
    if not 0 < a.steps <= 1000 or not 0 < a.seconds <= 1800:
        p.error("개발 진단은 최대1000step/1800초로 제한합니다.")
    folder = output(a.output)
    if folder.exists():
        p.error("기존 결과 폴더를 덮지 않습니다. 새 --output 경로를 지정하세요.")
    folder.mkdir(exist_ok=False)
    freeze_sources(folder)
    setup(42, a.threads)
    if a.action == "checkpoints":
        checkpoint_analysis(a.prepared, folder, a.experiments)
    elif a.action == "overfit":
        overfit(
            a.prepared,
            folder,
            steps=a.steps,
            seconds=a.seconds,
            product_id=a.product_id,
            loss=a.loss,
            lr=a.lr,
            resume=a.resume,
        )
    else:
        {
            "checkpoints": checkpoint_analysis,
            "alignment": alignment,
            "profile": profile,
            "source-check": source_check,
            "prior-check": prior_check,
            "native-prior-check": native_prior_check,
        }[a.action](a.prepared, folder)


if __name__ == "__main__":
    main()
