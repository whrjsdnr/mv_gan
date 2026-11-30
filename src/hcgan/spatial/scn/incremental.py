"""D0 통과 뒤에만 실행하는 D1~D6 실제 한 제품 과적합 검사입니다.

단계마다 같은 seed/제품/448 해상도/손실/학습률을 유지합니다. 단계가 실패하면 중단합니다.
가시성 라벨은 '해당 시점에 관측된 불량 존재'이며 같은 물리 인스턴스 정답이 아닙니다.
"""

import argparse
import json
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from hcgan.common import dump, guard, output, resources, setup

from .data import SpatialDataset
from .debug_losses import segmentation_loss
from .diagnose import data_composition
from .model import CrossViewSpatialFusion, HeatmapEncoder
from .rootcause import MinimalSegmenter, binary_metrics, environment, panels, select_positive
from .training import MemoryMonitor, fingerprints, forward_product


class IncrementalSegmenter(MinimalSegmenter):
    """D1 공유 Encoder/Decoder에 시점·융합·prior·존재 분류를 단계별 추가합니다."""

    def __init__(self, stage):
        super().__init__()
        self.stage = stage
        c = self.image_encoder.widths[-1]
        self.view = nn.Embedding(5, c) if stage >= 2 else None
        self.fusion = CrossViewSpatialFusion(c, "gated") if stage >= 3 else None
        self.heat = HeatmapEncoder(c, "cnn") if stage >= 4 else None
        self.visibility = nn.Linear(c, 1) if stage >= 5 else None

    def forward(self, views, category_ids, execution="sequential"):
        """5시점 RGB/ROI/prior만 받습니다. category는 호환 인자이며 D1~D5에서는 쓰지 않습니다."""
        features = []
        enc = []
        for j, v in enumerate(views):
            levels = self.image_encoder(v["image"], v["roi"])
            x = levels[-1]
            if self.view is not None:
                x = x + self.view.weight[j][None, :, None, None]
            if self.heat is not None:
                x = x + self.heat(v["heat"], x.shape[-2:])
            enc.append(x)
            features.append(levels)
        if len(enc) != 5:
            raise ValueError("C1~C5 다섯 시점이 필요합니다.")
        tokens = torch.stack([x.mean((2, 3)) for x in enc], 1)
        common = self.fusion(tokens) if self.fusion is not None else tokens[:, 0] * 0
        result = []
        for x, levels in zip(enc, features):
            x = x + common[:, :, None, None]
            decoded = self.decoder(x, levels)
            vis = (
                self.visibility(x.mean((2, 3))).squeeze(-1)
                if self.visibility is not None
                else x.mean((1, 2, 3)) * 0
            )
            result.append(
                {
                    "mask_logits": decoded[0],
                    "spatial_logits": decoded[1],
                    "visibility_logit": vis,
                    "visibility_probability": vis.sigmoid(),
                }
            )
        return {"views": result, "tokens": tokens, "common": common}


def run(prepared, destination, d0_report, steps=300, seconds=480, threads=2):
    """직전 단계가 IoU0.8/Recall0.9를 통과한 경우에만 다음 단계를 실행합니다."""
    previous = json.loads(Path(d0_report).read_text())
    if not previous["passed"]:
        raise ValueError("D0 실패: 다음 모듈을 추가하지 않습니다.")
    data = SpatialDataset(prepared, "train")
    weight = data_composition(data)["neg_per_pos"]
    pid = previous["config"]["product"]
    index, _ = select_positive(data, pid)
    reports = []
    for stage in range(1, 7):
        setup(42, threads)
        folder = destination / f"D{stage}"
        folder.mkdir()
        if stage == 6:
            from .model import MVSCN

            model = MVSCN(base=8, gradient_checkpointing=True)
        else:
            model = IncrementalSegmenter(stage)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0)
        initial = {n: p.detach().clone() for n, p in model.named_parameters()}
        rows = []
        reason = "STEP_LIMIT"
        stop = [False]
        started = time.monotonic()
        step = 0
        old = {
            s: signal.signal(s, lambda *_, stop=stop: stop.__setitem__(0, True))
            for s in (signal.SIGINT, signal.SIGTERM)
        }
        with MemoryMonitor() as monitor:
            try:
                for step in range(1, steps + 1):
                    guard(3072, 1536)
                    if stop[0] or time.monotonic() - started >= seconds:
                        reason = "SIGNAL" if stop[0] else "TIME_LIMIT"
                        step -= 1
                        break
                    tick = time.monotonic()
                    model.train()
                    opt.zero_grad(set_to_none=True)
                    result, labels = forward_product(model, data, index, "cpu")
                    valid = [(p, l) for p, l in zip(result["views"], labels) if l["mask_valid"]]
                    loss = sum(
                        segmentation_loss(p["mask_logits"], l["mask"], pos_weight=weight)
                        for p, l in valid
                    ) / max(1, len(valid))
                    if stage >= 5:
                        visible = [
                            (p, l) for p, l in zip(result["views"], labels) if l["visibility_valid"]
                        ]
                        loss = loss + 0.2 * sum(
                            torch.nn.functional.binary_cross_entropy_with_logits(
                                p["visibility_logit"],
                                p["visibility_logit"].new_full(
                                    p["visibility_logit"].shape, l["visibility"]
                                ),
                            )
                            for p, l in visible
                        ) / max(1, len(visible))
                    if stage == 6:
                        loss = loss + 0.2 * sum(
                            torch.nn.functional.binary_cross_entropy_with_logits(
                                torch.nn.functional.adaptive_max_pool2d(
                                    p["spatial_logits"], (64, 64)
                                ),
                                l["spatial_target"],
                            )
                            for p, l in zip(result["views"], labels)
                            if l["spatial_valid"]
                        ) / max(1, sum(l["spatial_valid"] for l in labels))
                    if not torch.isfinite(loss):
                        raise FloatingPointError("nonfinite loss")
                    loss.backward()
                    if any(
                        p.grad is not None and not torch.isfinite(p.grad).all()
                        for p in model.parameters()
                    ):
                        raise FloatingPointError("nonfinite gradient")
                    opt.step()
                    if step % 10 == 0 or step == 1:
                        model.eval()
                        with torch.no_grad():
                            result, labels = forward_product(model, data, index, "cpu")
                        counts = [
                            binary_metrics(p["mask_logits"], l["mask"])
                            for p, l in zip(result["views"], labels)
                            if l["mask_valid"]
                        ]
                        tp, fp, fn = [sum(x[k] for x in counts) for k in ("tp", "fp", "fn")]
                        metrics = {
                            "tp": tp,
                            "fp": fp,
                            "fn": fn,
                            "iou": tp / max(1, tp + fp + fn),
                            "recall": tp / max(1, tp + fn),
                        }
                        row = {
                            "stage": stage,
                            "step": step,
                            "loss": float(loss.detach()),
                            "seconds": time.monotonic() - tick,
                            **metrics,
                            **resources(),
                        }
                        rows.append(row)
                        print(json.dumps(row), flush=True)
                        with (folder / "metrics.jsonl").open("a") as f:
                            f.write(json.dumps(row) + "\n")
                        if metrics["iou"] >= 0.8 and metrics["recall"] >= 0.9:
                            reason = "DEBUG_TARGET_REACHED"
                            break
            finally:
                for s, handler in old.items():
                    signal.signal(s, handler)
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "global_step": step,
                        "stage": stage,
                        "product_id": pid,
                        "pos_weight": weight,
                        "provenance": fingerprints({"stage": stage, "lr": 0.003}, prepared),
                        "rng_torch": torch.get_rng_state(),
                        "rng_numpy": np.random.get_state(),
                        "rng_python": random.getstate(),
                        "stop_reason": reason,
                    },
                    folder / "checkpoint.pt",
                )
        panels(model.eval(), data, index, folder / "prediction.png", f"D{stage}")
        report = {
            "stage": stage,
            "product_id": pid,
            "steps": step,
            "stop_reason": reason,
            "last_metrics": rows[-1],
            "passed": reason == "DEBUG_TARGET_REACHED",
            "parameters": sum(p.numel() for p in model.parameters()),
            "peak_rss_mb": monitor.peak(),
            "seconds": time.monotonic() - started,
            "parameter_delta_l1": sum(
                float((p.detach() - initial[n]).abs().sum()) for n, p in model.named_parameters()
            ),
            "environment": environment(),
        }
        reports.append(report)
        dump(destination / "incremental_private.json", reports)
        if not report["passed"]:
            break
    return reports


def inspect_checkpoints(prepared, source_folder, destination):
    """중단 직전 저장 가중치의 정확한 최종 성능을 재계산합니다. optimizer를 실행하지 않습니다."""
    from hcgan.common import sha

    from .rootcause import verify_data

    data = SpatialDataset(prepared, "train")
    reports = []
    for stage in range(1, 7):
        path = Path(source_folder) / f"D{stage}/checkpoint.pt"
        if not path.exists():
            reports.append({"stage": stage, "status": "NOT_RUN"})
            continue
        guard(3072, 1536)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        verify_data(ck, prepared)
        if stage == 6:
            from .model import MVSCN

            model = MVSCN(base=8, gradient_checkpointing=True)
        else:
            model = IncrementalSegmenter(stage)
        model.load_state_dict(ck["model"], strict=True)
        index = next(i for i, p in enumerate(data.products) if p["product_id"] == ck["product_id"])
        with torch.no_grad():
            result, labels = forward_product(model.eval(), data, index, "cpu")
        views = [
            {
                "view": label["row"]["view"],
                "known": bool(label["mask_valid"]),
                **binary_metrics(pred["mask_logits"], label["mask"]),
            }
            for pred, label in zip(result["views"], labels)
        ]
        counts = [sum(v[k] for v in views if v["known"]) for k in ("tp", "fp", "fn")]
        tp, fp, fn = counts
        reports.append(
            {
                "stage": stage,
                "status": "RELOADED",
                "steps": ck["global_step"],
                "stop_reason": ck["stop_reason"],
                "checkpoint_sha256": sha(path),
                "views": views,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "iou": tp / max(1, tp + fp + fn),
                "recall": tp / max(1, tp + fn),
                "output_shapes": [list(p["mask_logits"].shape) for p in result["views"]],
            }
        )
        del model, result, labels
    dump(destination / "inspection_private.json", reports)
    return reports


def main():
    """입력 D0 보고서와 새 출력 폴더를 요구하여 통과 조건 생략과 기존 결과 덮어쓰기를 막습니다."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", default="artifacts/spatial/scn/fixture_448_v2")
    p.add_argument("--d0-report")
    p.add_argument(
        "--inspect", help="학습 없이 기존 incremental 결과 폴더의 checkpoint를 검사합니다."
    )
    p.add_argument("--output", required=True)
    p.add_argument("--threads", type=int, choices=[2, 4], default=2)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--seconds", type=float, default=480)
    a = p.parse_args()
    if not 1 <= a.steps <= 300 or not 0 < a.seconds <= 600:
        p.error("단계당 최대300step/600초입니다.")
    folder = output(a.output)
    folder.mkdir(exist_ok=False)
    setup(42, a.threads)
    if a.inspect:
        inspect_checkpoints(a.prepared, a.inspect, folder)
    elif a.d0_report:
        run(a.prepared, folder, a.d0_report, a.steps, a.seconds, a.threads)
    else:
        p.error("학습에는 --d0-report, 재검사에는 --inspect가 필요합니다.")


if __name__ == "__main__":
    main()
