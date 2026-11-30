"""두 개발자의 독립 진입점입니다. 미구현 연구 명령은 종료 코드 3을 반환합니다."""

import json
from pathlib import Path


def register(subparsers):
    """기존 hcgan CLI에 그룹만 추가하여 단일 시점 명령과 충돌하지 않습니다."""
    commands = {
        "spatial": [
            "doctor",
            "analyze-multiview",
            "analyze-visibility",
            "analyze-correspondence",
            "preview-sampling",
            "preview-projection",
            "export-conditions",
        ],
        "generative": ["doctor", "validate-input", "smoke-test", "train", "preview"],
        "integration": ["validate-contracts", "validate-fixtures", "smoke-test"],
    }
    for group, names in commands.items():
        p = subparsers.add_parser(group, help=f"{group} 담당자 독립 실행")
        children = p.add_subparsers(dest="team_command", required=True)
        for name in names:
            a = children.add_parser(name)
            if name in ["validate-input", "validate-contracts"]:
                a.add_argument("--conditions")
            if name == "train":
                a.add_argument("--config", required=True)
                a.add_argument("--run")
            if name in [
                "preview",
                "preview-projection",
                "export-conditions",
                "validate-input",
                "smoke-test",
                "validate-contracts",
            ]:
                a.add_argument(
                    "--provider",
                    choices=["mock", "existing", "real"],
                    default="existing",
                    help="Mock은 --provider mock으로 명시해야 합니다.",
                )
            if name in ["preview", "smoke-test"]:
                a.add_argument(
                    "--generator", choices=["mock", "existing", "real"], default="existing"
                )
                a.add_argument("--checkpoint")
            if group == "generative" and name == "smoke-test":
                a.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
                a.add_argument("--run", default="runs/team_b_real_smoke")
            if name in [
                "analyze-multiview",
                "validate-fixtures",
                "validate-contracts",
                "preview",
                "preview-projection",
                "export-conditions",
                "validate-input",
                "smoke-test",
            ]:
                a.add_argument("--data-root")
                a.add_argument("--category", default="bottle_cap")
            if name == "preview-sampling":
                a.add_argument("--category", default="toothbrush")
                a.add_argument("--view", default="C1")


def run(args):
    """실패를 성공 문구로 바꾸지 않습니다. 결과의 모드와 상태를 JSON으로 표시합니다."""
    try:
        from hcgan.common import ROOT, doctor, dump, setup

        setup()
        from hcgan.adapters.spatial_provider import spatial_provider

        name = args.team_command
        group = args.command
        provider_args = {}
        if getattr(args, "data_root", None):
            from hcgan.spatial.multiview_dataset import load_products

            normals = [
                p
                for p in load_products()
                if p.product_label == "OK" and p.category_name == args.category
            ]
            if not normals:
                raise ValueError("해당 품목의 정상 Fixture가 없습니다.")
            provider_args = {"product": normals[0], "data_root": Path(args.data_root).expanduser()}
        if name == "doctor":
            result = {
                "owner": group,
                "environment": doctor(),
                "contract_version": "mv-hcgan-contract-v1",
                "spatial_real": "NOT_IMPLEMENTED",
                "multiview_generator_real": "NOT_IMPLEMENTED",
            }
        elif name in ["validate-contracts", "validate-input"]:
            if args.conditions:
                from hcgan.adapters.condition_json import load_conditions

                inputs = load_conditions(args.conditions, getattr(args, "data_root", None))
                if inputs.provider_mode != args.provider:
                    raise ValueError("요청 provider와 Export 출처가 다릅니다.")
            else:
                inputs = spatial_provider(args.provider, **provider_args).build()
            inputs.validate(for_training=True)
            result = {
                "status": "VALID",
                "provider": args.provider,
                "logical_shape": "[B,5,3,H,W]",
                "lazy": True,
                "heatmap_channels": [
                    "defect_probability",
                    "confidence_map",
                    "rare_region_map",
                    "unseen_region_map",
                    "roi_mask",
                ],
                "latent_dim": 8,
            }
        elif name in ["analyze-multiview", "validate-fixtures"]:
            from hcgan.spatial.multiview_dataset import validate_fixture

            result = validate_fixture(args.data_root)
            if name == "analyze-multiview" and args.data_root:
                from hcgan.spatial.fixture_heatmaps import build_fixture_heatmaps

                result["heatmaps"] = build_fixture_heatmaps(args.data_root)
        elif name == "analyze-visibility":
            import pandas as pd

            from hcgan.spatial.cooccurrence import observed_cooccurrence

            d = pd.read_csv(ROOT / "tests/fixtures/multiview/fixture_views.csv")
            pivot = d.pivot(index="product_id", columns="view_id", values="observed_visibility")
            values = observed_cooccurrence(pivot[["C1", "C2", "C3", "C4", "C5"]].to_numpy())
            import numpy as np

            result = {
                "view_order": values["view_order"],
                "positive": values["positive"].tolist(),
                "known": values["known"].tolist(),
                "probability": np.where(values["known"] > 0, values["probability"], None).tolist(),
                "interpretation": values["interpretation"],
            }
        elif name == "analyze-correspondence":
            raise NotImplementedError(
                "NOT_IMPLEMENTED: A3 특징점/통계/부위/근사 대응 비교. 정답 없는 대응 오차를 만들지 않습니다."
            )
        elif name == "preview-sampling":
            from hcgan.spatial import preview

            result = {
                "path": preview(args.category, args.view),
                "scope": "EXISTING_SINGLE_VIEW_DEV_ONLY",
            }
        elif name in ["preview", "preview-projection"]:
            from hcgan.adapters.generator import generator_adapter, preview

            inputs = spatial_provider(args.provider, **provider_args).build()
            generator = getattr(args, "generator", "mock")
            if name == "preview-projection" and args.provider != "mock":
                raise NotImplementedError("NOT_IMPLEMENTED: 실제 시점 간 투영")
            out = generator_adapter(generator, getattr(args, "checkpoint", None)).generate(inputs)
            result = {
                "path": preview(inputs, out),
                "provider": args.provider,
                "generator": generator,
                "geometry": inputs.shared_conditions[0].geometry_status,
            }
        elif name == "export-conditions":
            from hcgan.integration.pipeline import export_conditions

            result = export_conditions(spatial_provider(args.provider, **provider_args).build())
        elif name == "train":
            from hcgan.generative.trainer import train_config

            result = train_config(args.config, args.run)
        elif name == "smoke-test":
            if group == "generative":
                if args.provider != "existing":
                    raise ValueError(
                        "가상 데이터 학습은 사용하지 않습니다. --provider existing 실제 기준선을 사용하세요."
                    )
                if args.device != "cpu":
                    raise ValueError("현재는 CPU 기준선만 검증합니다.")
                from hcgan.generative.trainer import smoke_existing

                result = smoke_existing(args.run)
            else:
                from hcgan.integration.pipeline import smoke

                result = smoke(args.provider, args.generator, args.checkpoint, **provider_args)
        else:
            raise NotImplementedError("NOT_IMPLEMENTED: " + name)
        dump(f"reports/{group}/{name}.json", result)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except NotImplementedError as exc:
        print(json.dumps({"status": "NOT_IMPLEMENTED", "message": str(exc)}, ensure_ascii=False))
        return 3
    except (ValueError, FileNotFoundError) as exc:
        print(json.dumps({"status": "FAILED", "message": str(exc)}, ensure_ascii=False))
        return 2
