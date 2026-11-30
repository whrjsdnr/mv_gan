"""실제448 RGB를 쓰는 제한된 MV-SCN 학습/재개/검증. 전체 학습은 자동 실행하지 않습니다."""

import json
import random
import shutil
import signal
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import yaml

from hcgan.common import digest, doctor, dump, guard, output, resources, setup, sha

from .data import SpatialDataset
from .losses import spatial_losses
from .model import MVSCN

TASK = "OBSERVED_RGB_DEFECT_LOCALIZATION_NOT_NORMAL_PLACEMENT"


class MemoryMonitor:
    """100ms 간격으로 프로세스와 자식 RSS를 관측합니다. OS high-water 전체를 보장하지는 않습니다."""

    def __init__(self):
        self.samples = deque(maxlen=128)
        self.peak_rss_mb = 0.0
        self.stop = threading.Event()
        self.thread = None

    def _sample(self):
        value = resources()
        self.peak_rss_mb = max(self.peak_rss_mb, value["rss_mb"])
        self.samples.append(value)

    def __enter__(self):
        def sample():
            while not self.stop.wait(0.1):
                self._sample()

        self._sample()
        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(timeout=1)
        self._sample()

    def peak(self):
        return self.peak_rss_mb


def config_load(path):
    """설정으로 최종 해상도를 바꾸는 것을 허용하지 않습니다. 전체 학습은 common 자료만 허용합니다."""
    with Path(path).open() as f:
        c = yaml.safe_load(f)
    if c.get("image_size") != 448:
        raise ValueError("최종 제품 해상도는448로 고정합니다.")
    if c.get("task") != TASK:
        raise ValueError(
            "정상 조건부 위치 생성의 지도 신호는 아직 없습니다. 관측 RGB 학습과 구분하세요."
        )
    if c.get("rule_only"):
        raise ValueError(
            "S0은 신경망 학습이 아닙니다. sample 명령의 실제 prior와 기존 위치 정책을 사용하세요."
        )
    if c.get("model", {}).get("morphology_mode") == "mask":
        raise ValueError("관측 마스크 지도학습에 정답 마스크를 조건으로 넣을 수 없습니다.")
    if c.get("max_steps", 0) < 1 or c.get("max_seconds", 0) <= 0 or c.get("max_epochs", 0) < 1:
        raise ValueError("양의 step/epoch/시간 제한이 필요합니다.")
    if c.get("loss_weights", {}).get("coordinate", 0) > 0:
        raise ValueError(
            "현재 준비 자료에는 동일 불량의 검증된 cross-view 좌표 정답이 없습니다. coordinate loss를0으로 두세요. 별도 대응 라벨 Adapter 연결이 필요합니다."
        )
    for key in ["checkpoint_keep_last", "eval_interval"]:
        if c.get(key) is not None and int(c[key]) < 1:
            raise ValueError(f"{key}는1 이상이어야 합니다.")
    if c.get("overfit_product_id") and c.get("require_common_train"):
        raise ValueError(
            "단일 제품 과적합은 학습 가능성 진단입니다. 본 학습 게이트와 함께 쓸 수 없습니다."
        )
    return c


def effective_weights(base, schedule, step):
    """단계적 학습 규칙을 적용한 현재 step의 손실 가중치를 돌려줍니다.

    schedule은 [{"until": step, "override": {항: 가중치}}] 형태이며 until 미만 step에만
    덮어씁니다. 마스크 중심으로 시작해 보조 항을 뒤에 여는 L5 실험에 사용합니다.
    """
    weights = dict(base)
    for rule in schedule or []:
        if step < int(rule["until"]):
            weights.update(rule.get("override", {}))
    return weights


def disk_precheck(folder, min_free_mb):
    """Checkpoint를 쓰기 전에 남은 디스크를 확인합니다. 부족하면 쓰지 않고 실패합니다."""
    free_mb = shutil.disk_usage(Path(folder)).free / 2**20
    if free_mb < min_free_mb:
        raise ValueError(f"Checkpoint 저장 공간이 부족합니다: {free_mb:.0f}MB < {min_free_mb}MB")
    return free_mb


def prune_interval_checkpoints(folder, keep_last):
    """이 실험 폴드의 주기 checkpoint만 최근 N개 남기고 지웁니다. 다른 실험은 건드리지 않습니다."""
    files = sorted(Path(folder).glob("checkpoint_[0-9]*.pt"))
    removed = []
    for old in files[:-keep_last] if len(files) > keep_last else []:
        old.unlink()
        removed.append(old.name)
    return removed


def fingerprints(c, prepared):
    """분할·prior·클래스·모델/손실 설정을 함께 추적합니다. 실행 시간 예산만 변경 가능하게 분리합니다."""
    state = json.loads((Path(prepared) / "state.json").read_text())
    compatibility = {
        k: v
        for k, v in c.items()
        if k
        not in [
            "max_steps",
            "max_seconds",
            "max_epochs",
            "run",
            "device",
            "threads",
            "checkpoint_interval",
            "checkpoint_keep_last",
            "checkpoint_best",
            "checkpoint_min_free_mb",
            "eval_interval",
            "validation_products",
        ]
    }
    return {
        "manifest_hash": state["manifest_hash"],
        "database_hash": sha(Path(prepared) / "data.sqlite"),
        "taxonomy_hash": state["taxonomy_sha256"],
        "crop_hash": state["crop_sha256"],
        "prior_hash": sha(Path(prepared) / "heatmaps/manifest.json"),
        "config_hash": digest(c),
        "resume_compat_hash": digest(compatibility),
        "source_code_hash": digest({p.name: sha(p) for p in Path(__file__).parent.glob("*.py")}),
        "git_commit": doctor()["git_commit"],
        "data_scope": state["scope"],
    }


def schedule_index(dataset, step):
    """품목/정상·NG 층을 번갈아 방문합니다. 시점은 따로 샘플링하지 않고 제품 전체를 유지합니다."""
    groups = {}
    for i, p in enumerate(dataset.products):
        if p.get("label_candidates", 1) == 0:
            continue
        groups.setdefault((p["category"], p["status"]), []).append(i)
    if not groups:
        raise ValueError("유효한 학습 제품이 없습니다.")
    keys = sorted(groups)
    key = keys[step % len(keys)]
    indices = groups[key]
    return indices[(step // len(keys)) % len(indices)]


def forward_product(model, dataset, index, device, execution="sequential"):
    """모델에는 RGB/ROI/Train prior만 보냅니다. 정답 마스크·중심·형태는 labels에만 보관합니다."""
    labels = []

    def stream():
        for frame in dataset.iter_views(index):
            labels.append(
                {k: v for k, v in frame.items() if k not in ["image", "heat", "heat_valid"]}
            )
            yield {k: frame[k].to(device) for k in ["image", "roi", "heat"]}

    category = torch.tensor([dataset.products[index]["category_id"]], device=device)
    result = model(stream(), category, execution=execution)
    return result, labels


def gradients(model):
    """가중치 감쇠만으로 바뀐 파라미터와 실제 loss gradient를 구분합니다."""
    groups = {}
    for name, p in model.named_parameters():
        if p.grad is not None:
            if not torch.isfinite(p.grad).all():
                raise FloatingPointError("NaN/Inf gradient: " + name)
            group = name.split(".")[0]
            groups[group] = groups.get(group, 0.0) + float(p.grad.detach().abs().sum())
    if not any(x > 0 for x in groups.values()):
        raise FloatingPointError("유효한 학습 Gradient가 없습니다.")
    return groups


def checkpoint_save(
    path, model, optimizer, scheduler, scaler, c, prepared, step, metrics, reason, partial=False
):
    """현재 새 실험의 재개 지점만 원자적으로 저장합니다. 기존 다른 실험은 건드리지 않습니다."""
    data = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "amp_scaler": scaler.state_dict(),
        "epoch": step // max(1, len(SpatialDataset(prepared))),
        "global_step": step,
        "config": c,
        "provenance": fingerprints(c, prepared),
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "losses": metrics,
        "stop_reason": reason,
        "partial_step": partial,
        "task": TASK,
        "trained_heads": [k for k, v in c["loss_weights"].items() if v > 0],
        "coordinate_supervision": c.get("coordinate_supervision", "none"),
    }
    p = output(path)
    tmp = p.with_suffix(".tmp.pt")
    torch.save(data, tmp)
    tmp.replace(p)


def restore(path, model, optimizer=None, scheduler=None, scaler=None, c=None, prepared=None):
    """출처가 확인된 자체 checkpoint만 읽습니다. 클래스/분할/prior/학습 설정 변경은 차단합니다."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("partial_step"):
        raise ValueError(
            "중간 optimizer 상태의 오류 checkpoint는 안전한 재개 지점이 아닙니다. 이전 완료 checkpoint를 사용하세요."
        )
    if c is not None:
        current = fingerprints(c, prepared)
        for key in [
            "manifest_hash",
            "database_hash",
            "taxonomy_hash",
            "crop_hash",
            "prior_hash",
            "resume_compat_hash",
        ]:
            if ck["provenance"][key] != current[key]:
                raise ValueError(f"Checkpoint {key} 변경으로 재개를 차단합니다.")
    model.load_state_dict(ck["model"])
    for obj, key in [(optimizer, "optimizer"), (scheduler, "scheduler"), (scaler, "amp_scaler")]:
        if obj is not None:
            obj.load_state_dict(ck[key])
    random.setstate(ck["rng_python"])
    np.random.set_state(ck["rng_numpy"])
    torch.set_rng_state(ck["rng_torch"])
    if ck["rng_cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ck["rng_cuda"])
    return ck


def evaluate(model, dataset, device="cpu", max_products=None, weights=None, options=None):
    """내부 Train 분리 검증만 측정합니다. UNKNOWN은 TP/FP/FN/가시성 분모에서 제외합니다."""
    was_training = model.training
    model.eval()
    counts = {
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "visibility_correct": 0,
        "visibility_known": 0,
        "mask_known": 0,
    }
    products = 0
    losses = []
    errors = []
    with torch.no_grad():
        for i, p in enumerate(dataset.products):
            if max_products is not None and products >= max_products:
                break
            guard()
            try:
                result, labels = forward_product(model, dataset, i, device)
            except ValueError as exc:
                errors.append({"product_id": p["product_id"], "error": str(exc)})
                continue
            total, _ = spatial_losses(result, labels, weights=weights, options=options)
            losses.append(float(total))
            products += 1
            for pred, label in zip(result["views"], labels):
                if label["mask_valid"]:
                    m = torch.sigmoid(pred["mask_logits"]).cpu() > 0.5
                    t = label["mask"].bool()
                    counts["tp"] += int((m & t).sum())
                    counts["fp"] += int((m & ~t).sum())
                    counts["fn"] += int((~m & t).sum())
                    counts["mask_known"] += 1
                if label["visibility_valid"]:
                    counts["visibility_known"] += 1
                    counts["visibility_correct"] += int(
                        (float(pred["visibility_probability"]) > 0.5) == bool(label["visibility"])
                    )
    model.train(was_training)
    return {
        "products": products,
        "images": products * 5,
        "mask_iou": counts["tp"] / max(1, counts["tp"] + counts["fp"] + counts["fn"]),
        "visibility_accuracy": counts["visibility_correct"] / max(1, counts["visibility_known"]),
        "known_counts": counts,
        "loss": float(np.mean(losses)) if losses else None,
        "errors": errors,
        "task": "OBSERVED_ANNOTATION_PRESENCE_NOT_SAME_INSTANCE_VISIBILITY",
        "split": dataset.split,
    }


def train(
    config_path,
    prepared,
    run=None,
    resume=None,
    max_steps=None,
    max_seconds=None,
    max_epochs=None,
    device=None,
):
    """10step Smoke 이후의 Tiny/Pilot/Full은 사용자가 직접 실행합니다."""
    c = config_load(config_path)
    for key, val in [
        ("max_steps", max_steps),
        ("max_seconds", max_seconds),
        ("max_epochs", max_epochs),
    ]:
        if val is not None:
            c[key] = val
    if device is not None:
        c["device"] = device
    if c["max_steps"] < 1 or c["max_epochs"] < 1 or c["max_seconds"] <= 0:
        raise ValueError("양의 실행 한도가 필요합니다.")
    setup(c["seed"], c["threads"])
    device = c.get("device", "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA를 사용할 수 없습니다. CPU 결과로 GPU 검증을 대체하지 않습니다.")
    data = SpatialDataset(prepared)
    valid = SpatialDataset(prepared, "internal_validation")
    if c.get("require_common_train") and (
        data.state["scope"] != "COMMON_TRAIN" or len(data.state["categories"]) != 30
    ):
        raise ValueError(
            "전체30품목 본 학습은 공통 Train 매니페스트가 필요합니다. DEV_ONLY로 대체하지 않습니다."
        )
    if not data.prior_manifest.exists():
        raise ValueError("먼저 build-priors로 내부 Train 전용 prior를 구축하세요.")
    overfit = c.get("overfit_product_id")
    if overfit:
        # 단일 제품 반복 학습은 일반화 평가가 아니라 모델/손실의 학습 가능성 검사입니다.
        chosen = [p for p in data.products if p["product_id"] == overfit]
        if not chosen:
            raise ValueError(f"overfit 대상 제품이 Train split에 없습니다: {overfit}")
        data.products = chosen
        valid = data
    path = output(Path(run or c["run"]) / "config.yaml").parent
    if (path / "checkpoint.pt").exists() and not resume:
        raise ValueError("기존 실험을 덮지 않습니다. 새 --run 또는 명시적 --resume을 사용하세요.")
    (path / "config.yaml").write_text(yaml.safe_dump(c))
    guard(c["rss_limit_mb"], c["min_available_mb"])
    model = MVSCN(**c["model"]).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=c["lr"], weight_decay=c.get("weight_decay", 0.01)
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda" and c.get("amp", True))
    step = 0
    resume_error = None
    if resume:
        ck = restore(resume, model, opt, scheduler, scaler, c, prepared)
        step = ck["global_step"]
        # 파일에 저장한 파라미터와 메모리의 복구 결과를 직접 비교합니다.
        resume_error = max(
            float((model.state_dict()[k].cpu() - v).abs().max()) for k, v in ck["model"].items()
        )
    initial = {k: p.detach().clone() for k, p in model.named_parameters()}
    completed = step
    best_score = (-1.0, float("-inf"))
    logs = []
    stop = [False]
    reason = "STEP_LIMIT"
    partial = False
    started = time.monotonic()
    old = {
        s: signal.signal(s, lambda *_: stop.__setitem__(0, True))
        for s in [signal.SIGINT, signal.SIGTERM]
    }
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    budget = min(c["max_steps"], c["max_epochs"] * max(1, len(data)))
    with MemoryMonitor() as monitor:
        try:
            for step in range(completed, budget):
                if stop[0] or time.monotonic() - started >= c["max_seconds"]:
                    reason = "SIGNAL" if stop[0] else "TIME_LIMIT"
                    break
                metrics = guard(c["rss_limit_mb"], c["min_available_mb"])
                tick = time.monotonic()
                opt.zero_grad(set_to_none=True)
                partial = True
                sum_loss = 0.0
                last_terms = {}
                known_masks = 0
                for micro in range(c.get("accumulation", 1)):
                    index = schedule_index(data, step * c.get("accumulation", 1) + micro)
                    weights_now = effective_weights(
                        c["loss_weights"], c.get("weight_schedule"), step
                    )
                    with torch.autocast(device_type=device, enabled=scaler.is_enabled()):
                        result, labels = forward_product(
                            model, data, index, device, c.get("execution", "sequential")
                        )
                        total, terms = spatial_losses(
                            result,
                            labels,
                            weights_now,
                            c.get("coordinate_supervision", "none"),
                            c.get("approximate_consistency", False),
                            c.get("loss_options"),
                        )
                    if not torch.isfinite(total):
                        raise FloatingPointError("Nonfinite loss")
                    scaler.scale(total / c.get("accumulation", 1)).backward()
                    sum_loss += float(total.detach()) / c.get("accumulation", 1)
                    last_terms = {k: float(v.detach()) for k, v in terms.items()}
                    known_masks += sum(bool(l["mask_valid"]) for l in labels)
                scaler.unscale_(opt)
                grad = gradients(model)
                guard(c["rss_limit_mb"], c["min_available_mb"])
                scaler.step(opt)
                scaler.update()
                scheduler.step()
                partial = False
                completed = step + 1
                if device == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.monotonic() - tick
                row = dict(
                    step=completed,
                    epoch=step // max(1, len(data)),
                    loss=sum_loss,
                    terms=last_terms,
                    gradient_l1=grad,
                    products=c.get("accumulation", 1),
                    images=5 * c.get("accumulation", 1),
                    known_mask_views=known_masks,
                    step_seconds=elapsed,
                    eta_seconds=(budget - completed) * elapsed,
                    **metrics,
                )
                logs.append(row)
                with (path / "metrics.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)
                if completed % c["checkpoint_interval"] == 0:
                    disk_precheck(path, c.get("checkpoint_min_free_mb", 256))
                    checkpoint_save(
                        path / f"checkpoint_{completed:06}.pt",
                        model,
                        opt,
                        scheduler,
                        scaler,
                        c,
                        prepared,
                        completed,
                        row,
                        "INTERVAL",
                    )
                    # Latest는 마지막 완료 step을 항상 가리킵니다. 중간 종료 시에도 여기서 재개합니다.
                    checkpoint_save(
                        path / "checkpoint.pt",
                        model,
                        opt,
                        scheduler,
                        scaler,
                        c,
                        prepared,
                        completed,
                        row,
                        "LATEST",
                    )
                    if c.get("checkpoint_keep_last"):
                        prune_interval_checkpoints(path, int(c["checkpoint_keep_last"]))
                    if (
                        c.get("checkpoint_best")
                        and completed % int(c.get("eval_interval", 100)) == 0
                    ):
                        current = evaluate(
                            model,
                            valid,
                            device,
                            c.get("validation_products", 2),
                            weights=c.get("loss_weights"),
                            options=c.get("loss_options"),
                        )
                        # IoU가 같으면(예: 둘 다0) validation loss가 낮은 쪽을 고릅니다.
                        score = (current["mask_iou"], -(current["loss"] or float("inf")))
                        if score > best_score:
                            best_score = score
                            checkpoint_save(
                                path / "checkpoint_best.pt",
                                model,
                                opt,
                                scheduler,
                                scaler,
                                c,
                                prepared,
                                completed,
                                {**row, "validation": current},
                                "BEST",
                            )
        except (MemoryError, FloatingPointError, torch.OutOfMemoryError) as exc:
            reason = type(exc).__name__ + ": " + str(exc)
        finally:
            for s, handler in old.items():
                signal.signal(s, handler)
            checkpoint_save(
                path / "checkpoint.pt",
                model,
                opt,
                scheduler,
                scaler,
                c,
                prepared,
                completed,
                logs[-1] if logs else {},
                reason,
                partial,
            )
    if partial:
        raise ValueError(
            "학습 step 중 오류입니다. 마지막 완료된 주기 checkpoint에서 재개하세요. " + reason
        )
    validation = evaluate(
        model,
        valid,
        device,
        c.get("validation_products", 2),
        weights=c.get("loss_weights"),
        options=c.get("loss_options"),
    )
    # 복구된 모델이 같은 실제448 입력에서 같은 logit을 반환하는지 확인합니다.
    restored = MVSCN(**c["model"]).to(device)
    restore(path / "checkpoint.pt", restored, c=c, prepared=prepared)
    model.eval()
    restored.eval()
    with torch.no_grad():
        a, _ = forward_product(model, data, 0, device)
        b, _ = forward_product(restored, data, 0, device)
        reload_error = max(
            float((x["mask_logits"] - y["mask_logits"]).abs().max())
            for x, y in zip(a["views"], b["views"])
        )
    summary = {
        "status": "CPU_SMOKE_VERIFIED" if device == "cpu" else "GPU_RUN_MEASURED",
        "task": TASK,
        "scope": data.state["scope"],
        "global_step": completed,
        "steps_this_invocation": len(logs),
        "stop_reason": reason,
        "seconds": time.monotonic() - started,
        "mean_step_seconds": float(np.mean([r["step_seconds"] for r in logs])) if logs else None,
        "peak_sampled_rss_mb": monitor.peak(),
        "parameters": sum(p.numel() for p in model.parameters()),
        "weight_delta_l1": sum(
            float((p.detach() - initial[k]).abs().sum()) for k, p in model.named_parameters()
        ),
        "checkpoint_parameter_restore_max_error": resume_error,
        "reloaded_mask_logit_max_error": reload_error,
        "output_shapes": [list(v["mask_logits"].shape) for v in a["views"]],
        "validation": validation,
        "provenance": fingerprints(c, prepared),
        "eligible_train_products": len(data),
        "overfit_product_id": overfit,
        "evaluation_meaning": (
            "SINGLE_PRODUCT_LEARNABILITY_NOT_GENERALIZATION" if overfit else "INTERNAL_VALIDATION"
        ),
        "supervised_candidate_products": sum(
            p.get("label_candidates", 1) > 0 for p in data.products
        ),
        "prior_excluded_products": data.excluded_products,
        "peak_allocated_vram_mb": torch.cuda.max_memory_allocated() / 2**20
        if device == "cuda"
        else None,
        "peak_reserved_vram_mb": torch.cuda.max_memory_reserved() / 2**20
        if device == "cuda"
        else None,
    }
    dump(path / f"summary_step_{completed:06}.json", summary)
    return summary


def profile(config_path, prepared):
    """실제448 5시점 forward/backward만 측정하고 optimizer로 학습하지 않습니다."""
    c = config_load(config_path)
    setup(c["seed"], c["threads"])
    device = c.get("device", "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    data = SpatialDataset(prepared)
    model = MVSCN(**c["model"]).to(device)
    guard()
    tick = time.monotonic()
    with MemoryMonitor() as monitor:
        result, labels = forward_product(model, data, 0, device, c.get("execution", "sequential"))
        total, _ = spatial_losses(result, labels, c["loss_weights"])
        total.backward()
        g = gradients(model)
    return {
        "scope": data.state["scope"],
        "optimizer_steps": 0,
        "seconds": time.monotonic() - tick,
        "peak_sampled_rss_mb": monitor.peak(),
        "parameters": sum(p.numel() for p in model.parameters()),
        "gradient_l1": g,
        "output_shapes": [list(v["mask_logits"].shape) for v in result["views"]],
        "model_config": c["model"],
    }


def profile_step_breakdown(config_path, prepared, steps=5, destination=None):
    """학습 step의 구간별 시간을 실측합니다. 최적화 주장이 아니라 측정이 목적입니다.

    데이터 로딩/디코딩, forward, loss, backward, gradient 집계, optimizer, checkpoint,
    validation을 분리해 잰다. gradient checkpointing과 thread 수의 영향도 비교할 수 있습니다.
    """
    c = config_load(config_path)
    setup(c["seed"], c["threads"])
    device = c.get("device", "cpu")
    data = SpatialDataset(prepared)
    model = MVSCN(**c["model"]).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=c["lr"], weight_decay=c.get("weight_decay", 0.01)
    )
    rows = []
    for step in range(steps):
        index = schedule_index(data, step)
        timing = {}
        t0 = time.monotonic()
        frames = list(data.iter_views(index))
        timing["data_load_decode"] = time.monotonic() - t0
        labels = [
            {k: v for k, v in frame.items() if k not in ["image", "heat", "heat_valid"]}
            for frame in frames
        ]

        def stream(material=frames):
            for frame in material:
                yield {k: frame[k].to(device) for k in ["image", "roi", "heat"]}

        category = torch.tensor([data.products[index]["category_id"]], device=device)
        t0 = time.monotonic()
        result = model(stream(), category, execution=c.get("execution", "sequential"))
        timing["forward"] = time.monotonic() - t0
        t0 = time.monotonic()
        total, _ = spatial_losses(
            result,
            labels,
            c["loss_weights"],
            c.get("coordinate_supervision", "none"),
            False,
            c.get("loss_options"),
        )
        timing["loss"] = time.monotonic() - t0
        t0 = time.monotonic()
        total.backward()
        timing["backward"] = time.monotonic() - t0
        t0 = time.monotonic()
        gradients(model)
        timing["gradient_audit"] = time.monotonic() - t0
        t0 = time.monotonic()
        opt.step()
        opt.zero_grad(set_to_none=True)
        timing["optimizer"] = time.monotonic() - t0
        rows.append(timing)
    # checkpoint/validation 비용은 별도로 한 번씩 잰다.
    t0 = time.monotonic()
    checkpoint_save(
        Path(prepared) / "profile_probe_ckpt.pt",
        model,
        opt,
        torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0),
        torch.amp.GradScaler("cuda", enabled=False),
        c,
        prepared,
        steps,
        {},
        "PROFILE",
    )
    ckpt_seconds = time.monotonic() - t0
    (Path(prepared) / "profile_probe_ckpt.pt").unlink(missing_ok=True)
    t0 = time.monotonic()
    evaluate(model, SpatialDataset(prepared, "internal_validation"), device, 2)
    valid_seconds = time.monotonic() - t0
    phases = list(rows[0].keys())
    summary = {
        "config": str(config_path),
        "threads": c["threads"],
        "gradient_checkpointing": c["model"].get("gradient_checkpointing", False),
        "steps": steps,
        "mean_seconds": {phase: float(np.mean([r[phase] for r in rows])) for phase in phases},
        "checkpoint_save_seconds": ckpt_seconds,
        "validation_2products_seconds": valid_seconds,
        "note": "data_load_decode는 iter_views 전체(읽기/디코딩/448 변환/prior 정렬)입니다.",
    }
    if destination:
        dump(destination, summary)
    return summary
