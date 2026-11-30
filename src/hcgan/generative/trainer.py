"""B 개발용: 기존 실제 단일 시점 학습과 Mock 계약 기능 시험을 분리합니다."""

import yaml

from hcgan.common import output


def smoke_train(*args, **kwargs):
    """가상 불량 패치 학습은 사용자 요청에 따라 사용하지 않습니다."""
    raise ValueError(
        "가상 데이터 학습은 사용하지 않습니다. 실제 데이터 기준선 smoke-test --provider existing을 실행하세요."
    )


def smoke_existing(run="runs/team_b_real_smoke"):
    """검증된 실제 Real-IAD 단일 시점 loader로 2step만 실행합니다. 멀티뷰 공동 학습은 아닙니다."""
    import json

    from hcgan.common import ROOT
    from hcgan.training import train

    if output(f"{run}/checkpoint.pt").exists():
        raise ValueError(
            "기존 학습 결과가 있습니다. --run으로 새 출력 폴더를 지정하세요. 덮어쓰지 않습니다."
        )
    config = json.loads((ROOT / "configs/cpu_smoke.yaml").read_text())
    config.update(steps=2, max_seconds=60, run=run)
    path = output(f"{run}/config_input.yaml")
    path.write_text(yaml.safe_dump(config))
    result = train(path, run=run)
    result["research_stage"] = "REAL_SINGLE_VIEW_BASELINE_ONLY"
    return result


def train_config(path, run=None):
    """기존 실제 데이터 학습기를 재사용합니다. 멀티뷰 공동 학습은 아직 미구현입니다."""
    with open(path) as stream:
        config = yaml.safe_load(stream)
    if config.get("provider_mode") != "existing":
        raise NotImplementedError(
            "NOT_IMPLEMENTED: 실제 멀티뷰 공동 학습. CPU baseline은 provider_mode: existing을 사용하세요."
        )
    from hcgan.training import train

    result = train(path, run=run)
    result["research_stage"] = "B1_EXISTING_SINGLE_VIEW_BASELINE_NOT_MV_TRAINING"
    return result
