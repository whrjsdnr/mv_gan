"""Mock 연결, 실제 모델 연결, 실제 공간 연구 미완료를 서로 구분합니다."""

from pathlib import Path

import pytest
import torch

from hcgan.adapters.condition_json import load_conditions
from hcgan.adapters.generator import ExistingGeneratorAdapter, MockGenerator
from hcgan.adapters.spatial_provider import MockSpatialProvider
from hcgan.common import ROOT
from hcgan.contracts import ContractError
from hcgan.integration.pipeline import export_conditions


def test_mock_pipeline_and_contract_roundtrip(tmp_path, monkeypatch):
    from hcgan import common

    monkeypatch.setattr(common, "ROOT", tmp_path)
    x = MockSpatialProvider(tensor_test_only=True).build()
    path = tmp_path / "conditions.json"
    export_conditions(x, str(path))
    loaded = load_conditions(path, load_view=x.load_view)
    torch.testing.assert_close(loaded.shared_latent, x.shared_latent)
    assert loaded.manifest_hash == x.manifest_hash
    y = MockGenerator().generate(loaded)
    y.validate(loaded)


def test_mock_geometry_cannot_be_claimed_real():
    x = MockSpatialProvider(tensor_test_only=True).build()
    x.provider_mode = "real"
    with pytest.raises(ContractError, match="MOCK"):
        x.validate()


def test_existing_trained_model_with_mock_spatial():
    """로컬 실제 학습 체크포인트가 있을 때만 실행합니다. 공유 ZIP에는 가중치가 없습니다."""
    cp = ROOT / "runs/cpu_pilot_validated/checkpoint.pt"
    if not cp.exists():
        pytest.skip(
            "로컬 CPU 학습 가중치 미포함; UNTRAINED 모델 계약 시험은 별도로 항상 실행합니다."
        )
    x = MockSpatialProvider(size=128, tensor_test_only=True).build()
    y = ExistingGeneratorAdapter(cp).generate(x)
    assert y.generator_mode == "existing" and y.provider_mode == "mock"
    assert "DEV_ONLY" in y.generator_version
    y.validate(x)


def test_unknown_probability_json_roundtrip(tmp_path, monkeypatch):
    """실제 미관측 H의 NaN은 JSON null로 옮기고 다시 NaN으로 복원합니다."""
    import numpy as np

    from hcgan import common

    monkeypatch.setattr(common, "ROOT", tmp_path)
    x = MockSpatialProvider(tensor_test_only=True).build()
    x.view_conditions[0][0].heatmap[0, 0, 0] = np.nan
    x.view_conditions[0][0].heatmap[1, 0, 0] = 0
    path = tmp_path / "unknown.json"
    export_conditions(x, str(path))
    y = load_conditions(path, load_view=x.load_view)
    assert np.isnan(y.view_conditions[0][0].heatmap[0, 0, 0])
    y.validate()


def test_real_observation_provider_keeps_missing_masks_unknown():
    """실제 파일이 있는 환경에서만 관측 기준선과 UNKNOWN 보존을 추가 검사합니다."""
    from hcgan.adapters.observation_provider import ObservationSpatialProvider

    root = Path.home() / "MV/dataset"
    maps = ROOT / "artifacts/team/fixture_heatmaps/bottle_cap/C1.npz"
    if not root.exists() or not maps.exists():
        pytest.skip("실제 공유 데이터와 파생 GT 히트맵 연결 후 실행하는 검사입니다.")
    x = ObservationSpatialProvider(data_root=root).build()
    assert x.provider_mode == "existing" and x.shared_conditions[0].geometry_status == "APPROXIMATE"
    assert any(v.visibility_status == "UNKNOWN" for v in x.view_conditions[0])
    for j, v in enumerate(x.view_conditions[0]):
        if v.visibility_status == "UNKNOWN":
            assert not x.visibility_valid[0, j]
    cp = ROOT / "runs/cpu_pilot_validated/checkpoint.pt"
    if cp.exists():
        y = ExistingGeneratorAdapter(cp).generate(x)
        for j, v in enumerate(x.view_conditions[0]):
            if v.visibility_status == "UNKNOWN":
                torch.testing.assert_close(y.generated_images[j], x.load_view(j), rtol=0, atol=0)
