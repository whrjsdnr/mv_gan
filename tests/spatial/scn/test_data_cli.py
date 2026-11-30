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
    assert not any(f["coordinate_valid"] for f in a)
    assert any(f["transform"]["crop"] != [0, 0, f["row"]["width"], f["row"]["height"]] for f in a)


def test_actual_checkpoint_resume_version_guard():
    """실제 Smoke checkpoint가 있을 때만 복구와 설정 불일치 차단을 검사합니다."""
    import copy

    from hcgan.spatial.scn.model import MVSCN
    from hcgan.spatial.scn.training import restore

    cp = ROOT / "runs/spatial/scn_smoke_448_real/checkpoint.pt"
    if not cp.exists():
        pytest.skip("현재 개발 PC의 실제 Smoke checkpoint가 필요합니다.")
    ck = torch.load(cp, map_location="cpu", weights_only=False)
    model = MVSCN(**ck["config"]["model"])
    loaded = restore(cp, model, c=ck["config"], prepared=PREPARED)
    assert loaded["global_step"] == 10
    bad = copy.deepcopy(ck["config"])
    bad["lr"] = 0.003
    with pytest.raises(ValueError, match="resume_compat_hash"):
        restore(cp, model, c=bad, prepared=PREPARED)


def test_448_core_export_and_local_heat_bridge():
    """기존 reader의 callback을 이용하여 이미지 보간과 prior의 Crop 정합을 유지합니다."""
    from hcgan.spatial.scn.export import iter_gan_views, load_gan_conditions

    path = ROOT / "artifacts/spatial/scn/gan_export_448/gan_conditions.json"
    if not path.exists():
        pytest.skip("실제448 GAN 조건 Export 후 실행하는 검사입니다.")
    inputs, meta = load_gan_conditions(path, PREPARED)
    assert meta["a_loader_rgb_max_error"] == 0
    assert inputs.provider_mode == "existing"
    frames = list(iter_gan_views(inputs))
    assert len(frames) == 5
    for f in frames:
        assert f["image"].shape == (1, 3, 448, 448)
        assert f["heatmap_contract_order"].shape == (1, 5, 448, 448)
        assert not (f["target_mask"].bool() & ~f["roi_mask"].bool()).any()
    assert all(v.visibility_status == "UNKNOWN" for v in inputs.view_conditions[0])
