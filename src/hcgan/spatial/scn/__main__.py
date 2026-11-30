"""공통 hcgan CLI를 수정하지 않는 개발자 A 전용 명령 진입점입니다."""

import argparse
import json
import os
from pathlib import Path

for name, value in {
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}.items():
    os.environ.setdefault(name, value)


def parser():
    """공통 계약 변경 승인 없이 독립적으로 사용 가능한 A 전용 CLI를 만듭니다."""
    p = argparse.ArgumentParser(
        prog="python -m hcgan.spatial.scn",
        description="MV-SCN 실제448 공간 모델. RGB 합성이나 가상 데이터 학습은 하지 않습니다.",
    )
    s = p.add_subparsers(dest="command", required=True)
    s.add_parser("doctor")
    a = s.add_parser("prepare")
    a.add_argument("--data-root", required=True)
    a.add_argument("--prepared", required=True)
    a.add_argument("--manifest")
    a.add_argument("--crop-manifest")
    a.add_argument("--scope", choices=["dev_fixture", "dev_all", "common"], default="common")
    a = s.add_parser("build-priors")
    a.add_argument("--prepared", required=True)
    a.add_argument("--max-products", type=int)
    for command in ["validate-data", "analyze"]:
        a = s.add_parser(command)
        a.add_argument("--prepared", required=True)
        a.add_argument("--output", required=True)
        a.add_argument("--decode", action="store_true")
        a.add_argument("--max-products", type=int)
        a.add_argument("--max-seconds", type=float, default=300)
    a = s.add_parser("structure")
    a.add_argument("--config", default="configs/spatial/spatial_cpu_smoke_448.yaml")
    a = s.add_parser("profile")
    a.add_argument("--config", default="configs/spatial/spatial_cpu_smoke_448.yaml")
    a.add_argument("--prepared", required=True)
    a.add_argument("--output", required=True)
    for command in ["train", "smoke", "tiny", "pilot", "full", "resume"]:
        a = s.add_parser(command)
        a.add_argument("--prepared", required=True)
        a.add_argument("--config")
        a.add_argument("--run")
        a.add_argument("--resume", required=command == "resume")
        a.add_argument("--max-steps", type=int)
        a.add_argument("--max-epochs", type=int)
        a.add_argument("--max-seconds", type=float)
        a.add_argument("--device", choices=["cpu", "cuda"])
    a = s.add_parser("validate")
    a.add_argument("--checkpoint", required=True)
    a.add_argument("--prepared", required=True)
    a.add_argument("--max-products", type=int)
    a.add_argument("--output", required=True)
    for command in ["generate", "export-conditions"]:
        a = s.add_parser(command)
        a.add_argument("--checkpoint", required=True)
        a.add_argument("--prepared", required=True)
        a.add_argument("--product-id", required=True)
        a.add_argument("--condition-mask", required=True)
        a.add_argument("--defect-class-id", type=int, required=True)
        a.add_argument(
            "--split", choices=["train", "internal_validation"], default="internal_validation"
        )
        a.add_argument("--output", required=True)
        a.add_argument("--visibility-confidence", type=float, default=0.75)
        a.add_argument("--threshold", type=float, default=0.5)
        a.add_argument("--allow-uncalibrated-proposals", action="store_true")
    a = s.add_parser("export-model")
    a.add_argument("--checkpoint", required=True)
    a.add_argument("--output", required=True)
    a = s.add_parser("diagnose")
    a.add_argument("--prepared", required=True)
    a.add_argument("--checkpoint", action="append", required=True)
    a.add_argument("--output", required=True)
    a.add_argument("--max-products", type=int)
    a.add_argument(
        "--split",
        choices=["train", "internal_validation", "both"],
        default="both",
    )
    a = s.add_parser("visualize")
    a.add_argument("--prepared", required=True)
    a.add_argument("--checkpoint", required=True)
    a.add_argument("--product-id", required=True)
    a.add_argument("--split", choices=["train", "internal_validation"], default="train")
    a.add_argument("--threshold", type=float, default=0.5)
    a.add_argument("--output", required=True)
    a = s.add_parser("term-gradients")
    a.add_argument("--prepared", required=True)
    a.add_argument("--checkpoint", required=True)
    a.add_argument("--products", type=int, default=3)
    a.add_argument("--output", required=True)
    a = s.add_parser("overfit-cause")
    a.add_argument("--prepared", required=True)
    a.add_argument("--checkpoint", required=True)
    a.add_argument("--max-products", type=int)
    a.add_argument("--output", required=True)
    a = s.add_parser("stage1-train")
    a.add_argument("--prepared", required=True)
    a.add_argument("--config", required=True)
    a.add_argument("--run")
    a.add_argument("--resume")
    a.add_argument("--max-steps", type=int)
    a.add_argument("--max-seconds", type=float)
    a = s.add_parser("rgb-audit")
    a.add_argument("--prepared", required=True)
    a.add_argument("--checkpoint", required=True)
    a.add_argument("--split", choices=["train", "internal_validation"], default="internal_validation")
    a.add_argument("--max-products", type=int)
    a.add_argument("--output", required=True)
    a = s.add_parser("sample")
    a.add_argument("--prepared", required=True)
    a.add_argument("--product-id", required=True)
    a.add_argument("--view", choices=["C1", "C2", "C3", "C4", "C5"], required=True)
    a.add_argument("--source-mask", required=True)
    a.add_argument(
        "--policy",
        choices=["random", "frequency", "rare", "unseen", "boundary", "hybrid"],
        required=True,
    )
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--output", required=True)
    a = s.add_parser("morphology")
    a.add_argument("--source-mask", required=True)
    a.add_argument("--output", required=True)
    a.add_argument("--scale", type=float, default=1.0)
    a.add_argument("--angle", type=float, default=0.0)
    a.add_argument("--operation", choices=["erode", "dilate", "skeleton"])
    a.add_argument("--seed", type=int, default=42)
    a = s.add_parser("common30k")
    a.add_argument("--source", required=True)
    a.add_argument("--output", required=True)
    a.add_argument("--seed", type=int, default=42)
    return p


def main():
    """실행하지 못한 작업은 명시적인 종료 코드2와 실제 원인을 반환합니다."""
    a = parser().parse_args()
    try:
        from hcgan.common import ROOT, doctor, dump, output, setup, sha

        setup()
        if a.command == "doctor":
            result = {
                "environment": doctor(),
                "final_image_size": 448,
                "heatmap_size": 64,
                "cli_namespace": "hcgan.spatial.scn",
                "common_contract_unchanged": True,
                "normal_placement_supervision": "BLOCKED",
                "coordinate_correspondence": "NOT_AVAILABLE",
            }
        elif a.command == "prepare":
            from .data import DEFAULT_CROP, prepare

            result = prepare(
                a.data_root, a.prepared, a.manifest, a.scope, a.crop_manifest or DEFAULT_CROP
            )
        elif a.command == "build-priors":
            from .data import build_priors

            result = build_priors(a.prepared, a.max_products)
        elif a.command in ["validate-data", "analyze"]:
            from .analysis import analyze_pixels, metadata_report
            from .data import SpatialDataset

            result = metadata_report(a.prepared, Path(a.output) / "metadata.json")
            if a.command == "validate-data":
                data = SpatialDataset(a.prepared)
                # 원본 파일 존재 검사는 이미지 decode와 구분하여 기록합니다.
                from hcgan.data import source

                for p in data.products:
                    for r in data.rows(p["product_id"]):
                        source(data.state["data_root"], r["image_path"])
                        if r["mask_path"]:
                            source(data.state["data_root"], r["mask_path"])
                result["actual_paths_checked"] = True
                dump(Path(a.output) / "metadata.json", result)
            if a.decode:
                result["pixels"] = analyze_pixels(
                    a.prepared, Path(a.output) / "pixels", a.max_products, a.max_seconds
                )
        elif a.command == "structure":
            from .model import MVSCN
            from .training import config_load

            config = config_load(a.config)
            model = MVSCN(**config["model"])
            result = {
                "model": str(model),
                "parameters": sum(p.numel() for p in model.parameters()),
                "image_shapes": ["[B,3,448,448]", "224", "112", "56", "28", "14"],
                "output_masks": "[B,5,1,448,448]",
                "task": config["task"],
                "config": config,
            }
        elif a.command == "profile":
            from .training import profile

            if Path(a.output).exists():
                raise ValueError("기존 profile을 덮지 않습니다. 새 --output을 사용하세요.")
            result = profile(a.config, a.prepared)
            dump(a.output, result)
        elif a.command in ["train", "smoke", "tiny", "pilot", "full", "resume"]:
            from .training import train

            kind = a.command if a.command in ["smoke", "tiny", "pilot", "full"] else "smoke"
            config = a.config or ROOT / f"configs/spatial/spatial_cpu_{kind}_448.yaml"
            result = train(
                config,
                a.prepared,
                a.run,
                a.resume,
                a.max_steps,
                a.max_seconds,
                a.max_epochs,
                a.device,
            )
        elif a.command == "validate":
            import torch

            from .data import SpatialDataset
            from .model import MVSCN
            from .training import evaluate, restore

            ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
            model = MVSCN(**ck["config"]["model"])
            restore(a.checkpoint, model, c=ck["config"], prepared=a.prepared)
            result = evaluate(
                model,
                SpatialDataset(a.prepared, "internal_validation"),
                max_products=a.max_products,
                weights=ck["config"].get("loss_weights"),
                options=ck["config"].get("loss_options"),
            )
            dump(a.output, result)
        elif a.command in ["generate", "export-conditions"]:
            from .export import export_conditions

            if (Path(a.output) / "metadata.json").exists():
                raise ValueError("기존 조건을 덮지 않습니다. 새 --output을 사용하세요.")
            result = export_conditions(
                a.checkpoint,
                a.prepared,
                a.condition_mask,
                a.defect_class_id,
                a.output,
                a.product_id,
                a.split,
                a.visibility_confidence,
                a.threshold,
                a.allow_uncalibrated_proposals,
            )
        elif a.command == "diagnose":
            from .diagnose import compare_checkpoints

            splits = ("train", "internal_validation") if a.split == "both" else (a.split,)
            result = compare_checkpoints(
                a.checkpoint, a.prepared, a.output, max_products=a.max_products, splits=splits
            )
            result["splits_measured"] = list(splits)
        elif a.command == "visualize":
            import torch

            from .data import SpatialDataset
            from .diagnose import visualize_product
            from .model import MVSCN
            from .training import restore

            ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
            model = MVSCN(**ck["config"]["model"])
            restore(a.checkpoint, model, c=ck["config"], prepared=a.prepared)
            data = SpatialDataset(a.prepared, a.split)
            index = next(
                (i for i, p in enumerate(data.products) if p["product_id"] == a.product_id), None
            )
            if index is None:
                raise ValueError(f"제품이 {a.split}에 없습니다: {a.product_id}")
            result = visualize_product(model, data, index, a.output, a.threshold)
            dump(Path(a.output) / "visualize.json", result)
        elif a.command == "term-gradients":
            from .diagnose import gradient_report

            result = gradient_report(a.checkpoint, a.prepared, a.output, products=a.products)
        elif a.command == "overfit-cause":
            from .diagnose import overfitting_cause

            result = overfitting_cause(
                a.checkpoint, a.prepared, a.output, max_products=a.max_products
            )
        elif a.command == "stage1-train":
            from .stage1 import train_stage1

            result = train_stage1(
                a.config, a.prepared, a.run, a.resume, a.max_steps, a.max_seconds
            )
        elif a.command == "rgb-audit":
            from .rgb_audit import rgb_dependency_audit

            result = rgb_dependency_audit(
                a.checkpoint, a.prepared, a.output, a.split, a.max_products
            )
        elif a.command == "export-model":
            import torch

            if Path(a.output).exists():
                raise ValueError("기존 모델을 덮지 않습니다.")
            ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
            torch.save(
                {
                    k: ck[k]
                    for k in [
                        "model",
                        "config",
                        "provenance",
                        "task",
                        "trained_heads",
                        "global_step",
                        "coordinate_supervision",
                    ]
                },
                output(a.output),
            )
            result = {
                "path": a.output,
                "sha256": sha(a.output),
                "format": "MV_SCN_STATE_DICT_NOT_ONNX",
                "scope": ck["provenance"]["data_scope"],
            }
        elif a.command == "sample":
            from .conditions import sample_condition

            result = sample_condition(
                a.prepared, a.product_id, a.view, a.source_mask, a.policy, a.output, a.seed
            )
        elif a.command == "common30k":
            from .common30k import build_common30k

            result = build_common30k(a.source, a.output, a.seed)
        elif a.command == "morphology":
            from .conditions import morphology_condition

            result = morphology_condition(
                a.source_mask, a.output, a.scale, a.angle, a.operation, a.seed
            )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except (ValueError, FileNotFoundError, MemoryError, KeyError) as exc:
        print(json.dumps({"status": "FAILED", "message": str(exc)}, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
