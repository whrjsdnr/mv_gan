"""기존 실험을 보존하는 작은 RGB 전용 최적화와 실제 마스크 통계입니다."""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import yaml

from hcgan.common import ROOT, dump, guard, output, setup, sha

from .data import SpatialDataset
from .debug_losses import segmentation_loss
from .rgb_data import pixel_distribution
from .stage1 import Stage1MVSCN, forward_stage1, train_stage1
from .stage1_review import Sweep
from .training import MemoryMonitor


def subset_data(n=None, product=None):
    """기존 ID 집합만 읽으며 새로운 benchmark를 추출하지 않습니다."""
    data = SpatialDataset(
        "artifacts/spatial/scn/common30k_train_448"
        if n
        else "artifacts/spatial/scn/fixture_448_v2",
        "train",
        roi_policy="none",
    )
    if n:
        ids = set(
            json.loads((ROOT / f"artifacts/spatial/scn/scaling/train_{n}.json").read_text())[
                "product_ids"
            ]
        )
        data.products = [p for p in data.products if p["product_id"] in ids]
    if product:
        data.products = [p for p in data.products if p["product_id"] == product]
    return data


def train_statistics(folder):
    """1000제품의 GT를 한 번만 순차 읽고100/300통계에 재사용합니다. RGB는 읽지 않습니다."""
    data = subset_data(1000)
    products = data.products
    per = {}
    for p in products:
        data.products = [p]
        per[p["product_id"]] = pixel_distribution(data)
    result = {}
    for n in (100, 300, 1000):
        ids = set(
            json.loads((ROOT / f"artifacts/spatial/scn/scaling/train_{n}.json").read_text())[
                "product_ids"
            ]
        )
        sums = {
            k: sum(per[pid][k] for pid in ids)
            for k in ("positive_pixels", "valid_pixels", "known_views", "unknown_views")
        }
        sums["negative_pixels"] = sums["valid_pixels"] - sums["positive_pixels"]
        sums["actual_ratio"] = sums["negative_pixels"] / sums["positive_pixels"]
        sums["products"] = n
        sums["configured_pos_weight"] = 461.909
        sums["configured_weight_is_subset_ratio"] = math.isclose(
            sums["actual_ratio"], 461.909, rel_tol=0.001
        )
        result[str(n)] = sums
    one = subset_data(product="pcb/NG/HS/S0001")
    result["single_product"] = pixel_distribution(one)
    result["single_C1"] = pixel_distribution(one, "C1")
    result["per_product"] = per
    dump(folder / "train_statistics_private.json", result)
    return result


def base_config():
    """작은 후보 검사: GT는 손실 전용, RGB3채널/5시점 공동 그래프/실제1제품입니다."""
    return {
        "stage": 1,
        "strict_rgb_only": True,
        "roi_policy": "none",
        "device": "cpu",
        "threads": 2,
        "seed": 42,
        "image_size": 448,
        "lr": 0.003,
        "weight_decay": 0.0,
        "max_steps": 30,
        "max_seconds": 120,
        "max_epochs": 100,
        "rss_limit_mb": 3072,
        "min_available_mb": 1536,
        "checkpoint_interval": 100,
        "checkpoint_best": False,
        "validation_products": 6,
        "loss_weights": {"mask": 1.0},
        "sampling_policy": "product_epoch",
        "model": {
            "base": 8,
            "max_channels": 128,
            "roi_input": False,
            "coordinate_input": False,
            "view_embedding": False,
            "fusion": "none",
            "highres_skip": False,
            "gradient_checkpointing": False,
        },
        "overfit_product_id": "pcb/NG/HS/S0001",
        "experiment_scope": "DEV_ONLY_SINGLE_PRODUCT_LOSS_SCREEN",
    }


def make_configs(destination):
    """가중치와 손실만 바꾸는 같은 데이터 실험을 준비하며 비율은 실제Train에서 계산합니다."""
    data = subset_data(product="pcb/NG/HS/S0001")
    stats = pixel_distribution(data)
    ratio = stats["pos_weight"]
    base = base_config()
    configs = []
    for tag, w in [
        ("w1", 1.0),
        ("w5", 5.0),
        ("w10", 10.0),
        ("w_sqrt", math.sqrt(ratio)),
        ("w50", 50.0),
        ("w118", 118.0),
        ("w_actual", ratio),
    ]:
        c = copy.deepcopy(base)
        c["loss_options"] = {"preset": "weighted_bce_dice", "pos_weight": w}
        c["run"] = "runs/spatial/stage1_optimization_v1/" + tag
        c["actual_train_distribution"] = stats
        p = destination / (tag + ".yaml")
        p.write_text(yaml.safe_dump(c, sort_keys=False))
        configs.append(str(p))
    for tag, opts in [
        (
            "weighted_bce_tversky",
            {
                "mask": {"type": "bce", "pos_weight": 10},
                "region": {"type": "tversky", "alpha": 0.3, "beta": 0.7},
            },
        ),
        ("focal_dice", {"mask": {"type": "focal", "gamma": 2}, "region": {"type": "dice"}}),
        ("focal_tversky", {"preset": "focal_tversky"}),
    ]:
        c = copy.deepcopy(base)
        c["loss_options"] = opts
        c["run"] = "runs/spatial/stage1_optimization_v1/" + tag
        c["actual_train_distribution"] = stats
        p = destination / (tag + ".yaml")
        p.write_text(yaml.safe_dump(c, sort_keys=False))
        configs.append(str(p))
    c = copy.deepcopy(base)
    c.update(
        max_steps=200, max_seconds=180, overfit_view="C1", overfit_goal=True, auto_pos_weight=True
    )
    c["loss_options"] = {"preset": "weighted_bce_dice"}
    c["run"] = "runs/spatial/stage1_optimization_v1/minimal_C1"
    (destination / "minimal_C1.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    dump(
        destination / "screen_manifest.json",
        {
            "configs": configs,
            "actual_ratio": ratio,
            "steps": 30,
            "single_product": "pcb/NG/HS/S0001",
        },
    )
    return configs


def small_score(checkpoint):
    """단일 실제 제품Train의 threshold 진단이며 독립 제품 일반화로 보고하지 않습니다."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    m = Stage1MVSCN(**ck["config"]["model"])
    m.load_state_dict(ck["model"])
    m.eval()
    data = subset_data(product="pcb/NG/HS/S0001")
    score = Sweep()
    with torch.no_grad():
        r, labels, _, _ = forward_stage1(
            m, data, 0, "cpu", selected_view=ck["config"].get("overfit_view")
        )
        for p, l in zip(r["views"], labels):
            if l["mask_valid"]:
                score.update(
                    p["mask_logits"].sigmoid().numpy(), l["mask"].numpy(), p["mask_logits"].numpy()
                )
    return score.result()


def loss_screen(config_dir, folder):
    """동일30step의 작은 실험을 순차 실행합니다. 손실 비교는 잠정Train fit에 한정합니다."""
    plan = json.loads((Path(config_dir) / "screen_manifest.json").read_text())
    records = []
    for config in plan["configs"]:
        c = yaml.safe_load(Path(config).read_text())
        run = Path(c["run"])
        if run.exists():
            raise ValueError(
                "기존 실험을 자동 덮어쓰기/재실행하지 않습니다. 새 설정 경로를 사용하세요."
            )
        print("SCREEN", Path(config).stem, flush=True)
        summary = train_stage1(config, "artifacts/spatial/scn/fixture_448_v2")
        score = small_score(run / "checkpoint.pt")
        records.append(
            {
                "name": Path(config).stem,
                "summary": summary,
                "score": score,
                "checkpoint_sha256": sha(run / "checkpoint.pt"),
            }
        )
        dump(folder / "loss_screen_private.json", records)
    return records


def architecture_smoke(folder):
    """실제 RGB/GT로 각 후보1step만 검증합니다. 품질 비교나 충분한 학습으로 보고하지 않습니다."""
    data = subset_data(product="pcb/NG/HS/S0001")
    cases = {
        "p0_highres": {"highres_skip": True},
        "p1_highres": {"view_embedding": True, "highres_skip": True},
        "p3": {"view_embedding": True, "fusion": "gated", "highres_skip": True},
        "p3_residual": {
            "view_embedding": True,
            "fusion": "gated",
            "highres_skip": True,
            "residual_fusion": True,
        },
        "base16": {
            "base": 16,
            "view_embedding": True,
            "fusion": "gated",
            "highres_skip": True,
            "gradient_checkpointing": True,
        },
    }
    records = []
    for seed in (42, 43):
        for name, options in cases.items():
            setup(seed, 2)
            guard(3072, 1536)
            c = {
                "base": 8,
                "max_channels": 128,
                "roi_input": False,
                "coordinate_input": False,
                **options,
            }
            m = Stage1MVSCN(**c)
            opt = torch.optim.AdamW(m.parameters(), lr=0.0002)
            before = {k: v.detach().clone() for k, v in m.named_parameters()}
            tick = time.monotonic()
            with MemoryMonitor() as monitor:
                r, labels, _, _ = forward_stage1(m, data, 0, "cpu")
                loss = (
                    sum(
                        segmentation_loss(
                            p["mask_logits"], l["mask"], kind="weighted_bce_dice", pos_weight=10
                        )
                        for p, l in zip(r["views"], labels)
                    )
                    / 5
                )
                loss.backward()
                guard(3072, 1536)
                finite = all(
                    torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None
                )
                if not finite:
                    raise FloatingPointError("nonfinite gradient")
                opt.step()
            records.append(
                {
                    "name": name,
                    "seed": seed,
                    "optimizer_steps": 1,
                    "loss": float(loss.detach()),
                    "parameters": sum(p.numel() for p in m.parameters()),
                    "seconds": time.monotonic() - tick,
                    "peak_rss_mb": monitor.peak(),
                    "finite_gradients": finite,
                    "parameter_delta_l1": sum(
                        float((v.detach() - before[k]).abs().sum()) for k, v in m.named_parameters()
                    ),
                    "residual_gate": float(m.residual_gate.detach())
                    if m.residual_gate is not None
                    else None,
                    "quality_comparison_valid": False,
                }
            )
            dump(folder / "architecture_smoke_private.json", records)
            del m, opt, r, loss, labels, before
    return records


def exposure_plan(folder):
    """1/3/5/10회 노출 계획은 제품epoch 순서를 사용합니다. 기존150step 결과는 그대로 둡니다."""
    from .rgb_scaling import approval_status

    records = []
    for n in (100, 300, 1000):
        for passes in (1, 3, 5, 10):
            c = base_config()
            c.pop("overfit_product_id")
            c.update(
                train_subset=f"artifacts/spatial/scn/scaling/train_{n}.json",
                eval_subset="artifacts/spatial/scn/scaling/validation_60.json",
                validation_products=60,
                train_product_count=n,
                max_steps=n * passes,
                max_epochs=passes,
                max_seconds=14400,
                lr=0.0002,
                require_approved_manifest=True,
                approval_file="manifests/common30k_v1/approval.json",
                experiment_scope="PENDING_APPROVED_MANIFEST_EXPOSURE_COMPARISON",
                loss_options={"preset": "weighted_bce_dice", "pos_weight": 10},
                run=f"runs/spatial/stage1_exposures/n{n}_passes{passes}",
            )
            path = folder / f"n{n}_passes{passes}.yaml"
            path.write_text(yaml.safe_dump(c, sort_keys=False))
            records.append(
                {
                    "products": n,
                    "passes": passes,
                    "planned_optimizer_steps": n * passes,
                    "theoretical_mean_exposure": passes,
                    "actual_visits": "NOT_RUN",
                    "fixed_validation_sha256": sha(c["eval_subset"]),
                    "config": str(path),
                }
            )
    dump(
        folder / "exposure_plan.json",
        {
            "records": records,
            "sampling_policy": "product_epoch",
            "approval": approval_status("manifests/common30k_v1/master_manifest.csv"),
            "long_training_executed": False,
        },
    )
    return records


def screen100(loss_file, folder):
    """단일제품 Train sweep 상위2개만100제품1회 노출로 확장합니다. 공식benchmark승인으로 간주하지 않습니다."""
    candidates = json.loads(Path(loss_file).read_text())
    if len(candidates) != 10 or any(x["summary"]["global_step"] != 30 for x in candidates):
        raise ValueError("동일30step 후보10개를 먼저 완료하세요.")
    selected = sorted(
        candidates, key=lambda x: (x["score"]["best_iou"]["iou"], x["score"]["auprc"]), reverse=True
    )[:2]
    records = []
    stats = json.loads(
        Path(
            "artifacts/spatial/stage1_optimization_v1/train_statistics/train_statistics_private.json"
        ).read_text()
    )["100"]
    for choice in selected:
        name = choice["name"]
        small = Path("runs/spatial/stage1_optimization_v1") / name
        c = yaml.safe_load((small / "config.yaml").read_text())
        c.pop("overfit_product_id", None)
        c.update(
            train_subset="artifacts/spatial/scn/scaling/train_100.json",
            eval_subset="artifacts/spatial/scn/scaling/validation_60.json",
            validation_products=60,
            train_product_count=100,
            max_steps=100,
            max_epochs=1,
            max_seconds=240,
            experiment_scope="DEV_ONLY_UNAPPROVED_CANDIDATE_100_SCREEN",
            actual_train_distribution=stats,
            run=f"runs/spatial/stage1_optimization_v1/screen100_{name}",
        )
        if name == "w_sqrt":
            c["loss_options"]["pos_weight"] = math.sqrt(stats["actual_ratio"])
        elif name == "w_actual":
            c["loss_options"]["pos_weight"] = stats["actual_ratio"]
        config = folder / f"screen100_{name}.yaml"
        config.write_text(yaml.safe_dump(c, sort_keys=False))
        print("SCREEN100", name, flush=True)
        result = train_stage1(config, "artifacts/spatial/scn/common30k_train_448")
        records.append(
            {
                "name": name,
                "selection_rule": "TOP2_TRAIN_SINGLE_PRODUCT_MAX_IOU_THEN_AP_NOT_VALIDATION",
                "summary": result,
            }
        )
        dump(folder / "screen100_private.json", records)
    return records


def main():
    """긴 본 학습 없이 메타데이터/작은 후보 실험만 실행합니다."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=[
            "stats",
            "configs",
            "loss-screen",
            "architecture-smoke",
            "exposure-plan",
            "screen100",
        ],
    )
    p.add_argument("--output", required=True)
    p.add_argument("--config-dir", default="configs/spatial/stage1_optimization_v1")
    p.add_argument(
        "--loss-file",
        default="artifacts/spatial/stage1_optimization_v1/loss_screen/loss_screen_private.json",
    )
    a = p.parse_args()
    setup(42, 2)
    folder = output(a.output)
    if folder.exists():
        p.error("기존결과를덮지않습니다.")
    folder.mkdir()
    if a.action == "stats":
        train_statistics(folder)
    elif a.action == "configs":
        make_configs(folder)
    elif a.action == "loss-screen":
        loss_screen(a.config_dir, folder)
    elif a.action == "exposure-plan":
        exposure_plan(folder)
    elif a.action == "screen100":
        screen100(a.loss_file, folder)
    else:
        architecture_smoke(folder)


if __name__ == "__main__":
    main()
