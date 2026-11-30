"""Public CLI; missing dependencies/data fail with actionable errors."""

import argparse
import json
import os
import sys
from pathlib import Path

for key, value in {
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}.items():
    os.environ.setdefault(key, value)


def parser():
    p = argparse.ArgumentParser(prog="hcgan", description="HCGAN bounded CPU research pipeline")
    s = p.add_subparsers(dest="command", required=True)
    s.add_parser("doctor", help="Record actual environment; CPU != GPU validation")
    a = s.add_parser("discover-assets", help="Read-only analysis asset search")
    a.add_argument("--root", default=str(Path.home() / "MV"))
    a = s.add_parser("audit-data")
    a.add_argument("--data-root", default=str(Path.home() / "MV/dataset"))
    a = s.add_parser("prepare-data", help="Common train adapter, otherwise explicit DEV_ONLY")
    a.add_argument("--data-root", default=str(Path.home() / "MV/dataset"))
    a.add_argument(
        "--metadata",
        default=str(
            Path.home() / "MV/outputs/filename_class_resolution_v1/image_metadata_with_split.csv"
        ),
    )
    a.add_argument("--common-manifest", help="Frozen common master CSV, never regenerated here")
    a.add_argument("--taxonomy", default=str(Path.home() / "MV/inference/classes_141.json"))
    a.add_argument("--category", default="toothbrush")
    a.add_argument("--view", default="C1")
    a.add_argument("--per-status", type=int, default=64)
    s.add_parser("build-heatmaps")
    s.add_parser("analyze-morphology")
    s.add_parser("validate-data")
    a = s.add_parser("preview-sampling")
    a.add_argument("--category", required=True)
    a.add_argument("--view", required=True)
    a = s.add_parser("smoke-test")
    a.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a.add_argument("--run", default="runs/cpu_smoke")
    a = s.add_parser("profile")
    a.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a.add_argument("--patch-size", type=int, choices=[64, 128, 256], default=64)
    a.add_argument("--threads", type=int, choices=[2, 4, 6], default=4)
    a.add_argument("--batch-size", type=int, choices=[1, 2, 4], default=1)
    a.add_argument("--steps", type=int, default=10)
    a.add_argument("--run")
    a = s.add_parser("train")
    a.add_argument("--config", required=True)
    a.add_argument("--resume")
    a.add_argument("--run")
    a = s.add_parser("generate")
    a.add_argument("--checkpoint", default="runs/cpu_tiny/checkpoint.pt")
    a.add_argument(
        "--policy",
        choices=[
            "random",
            "frequency",
            "rare",
            "unseen",
            "boundary",
            "hybrid",
            "rare_class",
            "novel_morphology",
        ],
        default="rare",
    )
    a.add_argument("--count", type=int, default=10)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--destination", default="artifacts/synthetic")
    a.add_argument("--novel", action="store_true")
    a = s.add_parser("quality-check")
    a.add_argument("--destination", default="artifacts/synthetic")
    a = s.add_parser("export-dataset")
    a.add_argument("--format", choices=["coco", "yolo"], required=True)
    a.add_argument("--destination", default="artifacts/synthetic")
    a.add_argument(
        "--include-review",
        action="store_true",
        help="Development review export; never silently approve",
    )
    from .team_cli import register

    register(s)
    return p


def main():
    a = parser().parse_args()
    if a.command in ["spatial", "generative", "integration"]:
        from .team_cli import run

        return run(a)
    try:
        from .common import ROOT, doctor, dump, output, setup

        if a.command not in ["train", "profile", "smoke-test"]:
            setup()
        if a.command == "doctor":
            result = doctor()
            dump("reports/environment.json", result)
        elif a.command == "discover-assets":
            from .audit import discover

            result = discover(a.root)
        elif a.command == "audit-data":
            from .audit import audit_data

            result = audit_data(a.data_root)
        elif a.command == "prepare-data":
            from .data import prepare

            result = prepare(
                a.data_root,
                a.metadata,
                a.common_manifest,
                a.taxonomy,
                a.category,
                a.view,
                a.per_status,
            )
        elif a.command == "build-heatmaps":
            from .spatial import build_heatmaps

            result = build_heatmaps()
        elif a.command == "analyze-morphology":
            from .data import analyze

            result = analyze()
        elif a.command == "preview-sampling":
            from .spatial import preview

            result = preview(a.category, a.view)
        elif a.command == "validate-data":
            from .common import sha
            from .data import PatchDataset, table, validate_split

            validate_split(table(ROOT / "manifests/source.csv"))
            hashes = json.loads((ROOT / "manifests/gan_manifest_sha256.json").read_text())
            for name, value in hashes.items():
                if sha(ROOT / "manifests" / name) != value:
                    raise ValueError(f"Manifest hash mismatch: {name}")
            dataset = PatchDataset()
            for i in range(len(dataset)):
                dataset[i]
            result = {"valid": True, "patch_pairs": len(dataset), "scope": dataset.state["scope"]}
        elif a.command in ["train", "profile", "smoke-test"]:
            import torch
            import yaml

            from .training import train

            if a.command == "train":
                result = train(a.config, a.resume, a.run)
            else:
                if a.device == "cuda" and not torch.cuda.is_available():
                    raise ValueError(
                        "CUDA unavailable. Run CPU validation locally; validate VRAM on teammate GPU"
                    )
                c = yaml.safe_load((ROOT / "configs/cpu_smoke.yaml").read_text())
                c["device"] = a.device
                if a.device == "cuda":
                    c["model"].update(base=32, max_channels=256)
                    c["discriminator"].update(base=32, max_channels=256)
                if a.command == "profile":
                    c.update(
                        patch_size=a.patch_size,
                        threads=a.threads,
                        batch_size=a.batch_size,
                        steps=a.steps,
                    )
                    c["run"] = a.run or (
                        f"runs/profile_{a.device}_{a.patch_size}_t{a.threads}_b{a.batch_size}"
                    )
                else:
                    c["run"] = a.run
                path = output(c["run"] + "/profile_config.yaml")
                path.write_text(yaml.safe_dump(c))
                result = train(path)
        elif a.command == "generate":
            from .quality import generate

            result = generate(a.checkpoint, a.policy, a.count, a.seed, a.destination, a.novel)
        elif a.command == "quality-check":
            from .quality import quality_check

            result = quality_check(a.destination)
        elif a.command == "export-dataset":
            from .quality import export_dataset

            result = export_dataset(a.format, a.destination, a.include_review)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except (ValueError, FileNotFoundError, MemoryError, KeyError) as exc:
        print(f"hcgan: {exc}", file=sys.stderr)
        return 2
