"""새 RGB3채널 P1~P5를 같은30step으로 순차 검증합니다. 전체 데이터 규모 학습은 하지 않습니다."""

import argparse
import json
from pathlib import Path

import yaml

from hcgan.common import digest, dump, output, sha

from .stage1 import train_stage1

CASES = [
    "p1_shared5",
    "p2_view",
    "p3_fusion",
    "p4_highres",
    "p5_bce",
    "p5_weighted_bce",
    "p5_dice",
    "p5_focal",
    "p5_tversky",
    "p5_focal_tversky",
]


def core_hash():
    """다른 터미널의 핵심 소스 변경이 다음 실험에 섞이지 않도록 검사합니다."""
    return digest(
        {
            name: sha(Path(__file__).parent / name)
            for name in [
                "model.py",
                "stage1.py",
                "data.py",
                "losses.py",
                "debug_losses.py",
                "rgb_data.py",
            ]
        }
    )


def run(prepared, folder, config_dir, only=None, p0_report=None, run_root=None):
    """P0 성공을 확인하고 고정 step 비교를 수행합니다. WBCE+Dice는 동일한P4 결과를 재사용합니다."""
    gate = Path("runs/spatial/rgb_only_v1/p0_single_image")
    summaries = [Path(p0_report)] if p0_report else list(gate.glob("summary_step_*.json"))
    if not summaries:
        raise ValueError("새 RGB-only P0를 먼저 실행하세요.")
    p0 = json.loads(max(summaries).read_text())
    if p0.get("model_config", {}).get("roi_input", True) or p0.get("model_config", {}).get(
        "coordinate_input", True
    ):
        raise ValueError("RGB3채널 P0 보고서만 허용합니다.")
    if p0["validation"]["mask_iou"] < 0.8 or p0["validation"]["recall"] < 0.9:
        raise ValueError("RGB-only P0 과적합 게이트 미통과: 다음모듈을추가하지않습니다.")
    frozen = core_hash()
    records = []
    for name in only or CASES:
        if core_hash() != frozen:
            raise ValueError("핵심 소스 변경 감지. 다음 실험을 중단합니다.")
        config_path = Path(config_dir) / (name + ".yaml")
        c = yaml.safe_load(config_path.read_text())
        if not c.get("strict_rgb_only") or c["max_steps"] > 30 or c["max_seconds"] > 180:
            raise ValueError("이 개발 비교는 RGB-only/30step/180초 이하만 허용합니다.")
        runpath = Path(run_root) / name if run_root else Path(c["run"])
        existing = sorted(runpath.glob("summary_step_*.json"))
        print("START", name, flush=True)
        if existing:
            actual = yaml.safe_load((runpath / "config.yaml").read_text())
            if (
                actual["model"] != c["model"]
                or actual["loss_options"]["preset"] != c["loss_options"]["preset"]
            ):
                raise ValueError("기존 실행 설정 불일치")
            summary = json.loads(existing[-1].read_text())
            reused = True
        else:
            summary = train_stage1(config_path, prepared, run=runpath)
            reused = False
        records.append({"experiment": name, "reused": reused, "summary": summary})
        dump(
            folder / "study_private.json",
            {"source_hash": frozen, "records": records, "p5_weighted_bce_dice_reuse": "p4_highres"},
        )
        print("DONE", name, summary["global_step"], summary["validation"], flush=True)
    return records


def main():
    """기존 결과를 지우지 않고 새 목록 파일에 실제 실행 근거를 기록합니다."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", default="artifacts/spatial/scn/fixture_448_v2")
    p.add_argument("--config-dir", default="configs/spatial/rgb_only_v1")
    p.add_argument("--output", required=True)
    p.add_argument("--only", nargs="+", choices=CASES)
    p.add_argument("--p0-report", help="다른 새 경로에 실행한 RGB3채널 P0 보고서")
    p.add_argument("--run-root", help="기존 실험을 보호하는 새 모델 결과 루트")
    a = p.parse_args()
    folder = output(a.output)
    if folder.exists():
        p.error("기존 연구목록을덮지않습니다.")
    folder.mkdir()
    run(a.prepared, folder, a.config_dir, a.only, a.p0_report, a.run_root)


if __name__ == "__main__":
    main()
