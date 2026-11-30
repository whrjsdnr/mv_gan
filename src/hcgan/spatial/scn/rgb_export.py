"""학습된 RGB Encoder를 Stage2 연구용으로 내보냅니다. 기존6채널 모델에 억지로 변환하지 않습니다."""

import argparse

import torch

from hcgan.common import dump, output, sha

from .stage1 import Stage1MVSCN, stage1_restore


def export(checkpoint, folder):
    """RGB3채널 encoder state/config/출처를 보존합니다. 팀원 GAN과 공통 계약은 변경하지 않습니다."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = ck["config"]["model"]
    if config.get("roi_input", True) or config.get("coordinate_input", True):
        raise ValueError("RGB3채널 Stage1 checkpoint가 아닙니다.")
    model = Stage1MVSCN(**config)
    stage1_restore(checkpoint, model)
    torch.save(
        {
            "encoder": model.image_encoder.state_dict(),
            "encoder_config": {
                k: config.get(k, v)
                for k, v in [
                    ("base", 8),
                    ("max_channels", 128),
                    ("roi_input", False),
                    ("coordinate_input", False),
                ]
            },
            "source_checkpoint_sha256": sha(checkpoint),
            "provenance": ck["provenance"],
            "task": "OBSERVED_RGB_SPATIAL_FEATURES_NOT_CONDITIONAL_GENERATION",
        },
        folder / "rgb_encoder.pt",
    )
    report = {
        "encoder_sha256": sha(folder / "rgb_encoder.pt"),
        "checkpoint_sha256": sha(checkpoint),
        "input_channels": 3,
        "image_size": 448,
        "view_order": ["C1", "C2", "C3", "C4", "C5"],
        "encoder_config": {
            k: config.get(k, v)
            for k, v in [
                ("base", 8),
                ("max_channels", 128),
                ("roi_input", False),
                ("coordinate_input", False),
            ]
        },
        "source_model_config": config,
        "source_steps": ck["global_step"],
        "scope": ck["provenance"]["data_scope"],
        "feature_resolutions": [448, 224, 112, 56, 28, 14],
        "stage2_status": "ADAPTER_REVIEW_REQUIRED_EXISTING_6_CHANNEL_WEIGHTS_NOT_SHAPE_COMPATIBLE",
        "conditions_in_stage1": [],
        "generative_or_contract_files_modified": False,
    }
    dump(folder / "encoder_metadata.json", report)
    return report


def main():
    """새 폴더에만 저장하며 checkpoint나 기존 내보내기를 덮지 않습니다."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    folder = output(a.output)
    if folder.exists():
        p.error("기존 내보내기 결과를 덮지 않습니다.")
    folder.mkdir()
    export(a.checkpoint, folder)


if __name__ == "__main__":
    main()
