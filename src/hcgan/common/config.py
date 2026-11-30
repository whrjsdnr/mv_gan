"""두 개발자가 함께 관리하는 K/Z/채널 순서 설정입니다."""

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_contract_config(path=None):
    """K는 heatmap_channels 길이이며 Z는 latent_dim입니다. 설정 오류는 즉시 알립니다."""
    with Path(path or PROJECT_ROOT / "configs/common/contracts.yaml").open() as f:
        config = yaml.safe_load(f)
    from hcgan.contracts.types import HEATMAP_CHANNELS, VERSION, VIEWS, ContractError

    if (
        tuple(config["view_order"]) != VIEWS
        or tuple(config["heatmap_channels"]) != HEATMAP_CHANNELS
        or config["version"] != VERSION
    ):
        raise ContractError("채널/시점/버전 변경은 계약 버전과 공동 승인이 필요합니다.")
    if (
        config["heatmap_size"] != 64
        or not isinstance(config["latent_dim"], int)
        or config["latent_dim"] < 1
    ):
        raise ContractError("히트맵은 64이고 latent_dim은 양의 정수여야 합니다.")
    return config
