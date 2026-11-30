#!/usr/bin/env python3
"""선택된 손실 위에서 아키텍처 ablation config를 생성합니다. 인자: mask loss JSON."""

import json
import sys
from pathlib import Path

import yaml

with open(Path(__file__).parent / "l0_baseline.yaml") as f:
    BASE = yaml.safe_load(f)


def main():
    loss_options = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    variants = {
        "a0_reference": {},  # 선택 손실 + 기존 구조(base8)
        "a1_base16": {"model": {"base": 16}},
        "a2_highres_skip": {"model": {"highres_skip": True}},
        "a3_defect_branch": {"model": {"defect_branch": True}},
        "a4_deep_supervision": {
            "model": {"deep_supervision": True},
            "loss_options_extra": {"deep_supervision_weight": 0.5},
        },
        "a5_no_fusion": {"model": {"fusion": "none"}},
        "a6_no_heat": {"model": {"heat_mode": "none"}},
    }
    out = Path(__file__).parent
    for name, change in variants.items():
        cfg = dict(BASE)
        cfg["model"] = {**BASE["model"], **change.get("model", {})}
        cfg["loss_options"] = {**loss_options, **change.get("loss_options_extra", {})}
        cfg["run"] = f"runs/spatial/arch_{name}"
        with open(out / f"{name}.yaml", "w") as f:
            f.write(
                "# 아키텍처 ablation: 선택 손실 고정, 448/5시점 유지. 생성기: make_ablation_configs.py\n"
            )
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=True)
    print("wrote", list(variants))


if __name__ == "__main__":
    main()
