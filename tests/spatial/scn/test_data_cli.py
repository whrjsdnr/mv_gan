"""실제 준비 자료가 있을 때 분할/448/LOO를 검증하며, 없으면 경로 부재만 명시합니다."""

import pytest
import torch

from hcgan.common import ROOT
from hcgan.spatial.scn.__main__ import parser
from hcgan.spatial.scn.data import SpatialDataset
from hcgan.spatial.scn.training import config_load

PREPARED = ROOT / "artifacts/spatial/scn/fixture_448_v2"


def test_all_cli_help():
    cli = parser()
    for name in cli._subparsers._group_actions[0].choices:
        with pytest.raises(SystemExit) as e:
            cli.parse_args([name, "--help"])
        assert e.value.code == 0


def test_full_config_is_not_lower_resolution():
    c = config_load(ROOT / "configs/spatial/spatial_cpu_full_448.yaml")
    assert c["image_size"] == 448 and c["require_common_train"]
    assert c["model"]["base"] == 8 and c["loss_weights"]["coordinate"] == 0


def test_real_data_split_transform_and_leave_one_out():
    if not (PREPARED / "state.json").exists():
        pytest.skip("실제 DEV_ONLY448 준비 자료 연결 후 실행하는 검사입니다.")
    train = SpatialDataset(PREPARED)
    valid = SpatialDataset(PREPARED, "internal_validation")
    assert len(train) == 18 and len(valid) == 6
    assert not {p["product_id"] for p in train.products} & {p["product_id"] for p in valid.products}
    a = list(train.iter_views(0, leave_one_out=True))
    b = list(train.iter_views(0, leave_one_out=False))
    assert len(a) == 5 and all(f["image"].shape == (1, 3, 448, 448) for f in a)
    assert all(f["heat"].shape == (1, 5, 64, 64) for f in a)
    assert any(not torch.equal(x["heat"], y["heat"]) for x, y in zip(a, b))
    assert all(f["row"]["source_split"] == "train" for f in a)
    assert any(f["transform"]["crop"] != [0, 0, f["row"]["width"], f["row"]["height"]] for f in a)
