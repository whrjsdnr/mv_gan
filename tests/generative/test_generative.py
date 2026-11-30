"""개발자 B는 공간 대응 연구 없이 명시적 Mock 조건으로 Shape와 Gradient를 검사합니다."""

import pytest
import torch

from hcgan.adapters.generator import ExistingGeneratorAdapter, MockGenerator, generator_adapter
from hcgan.adapters.spatial_provider import MockSpatialProvider
from hcgan.generative.generator import Generator
from hcgan.generative.shared_latent import shared_latent
from hcgan.generative.trainer import smoke_train


def test_same_latent_seed_is_reproducible():
    torch.testing.assert_close(shared_latent(seed=5), shared_latent(seed=5))
    assert not torch.equal(shared_latent(seed=5), shared_latent(seed=6))


def test_real_model_architecture_adapter_separate_from_mock(tmp_path):
    """미학습 가중치의 실제 PyTorch 모델 시험이며 실제 불량 학습이라고 보고하지 않습니다."""
    model = Generator(base=8, max_channels=32)
    cp = tmp_path / "untrained.pt"
    torch.save(
        {
            "generator": model.state_dict(),
            "config": {"model": {"base": 8, "max_channels": 32}},
            "scope": "UNTRAINED_FUNCTIONAL_ONLY",
        },
        cp,
    )
    inputs = MockSpatialProvider(tensor_test_only=True).build()
    y = ExistingGeneratorAdapter(cp).generate(inputs)
    assert y.generator_mode == "existing" and y.provider_mode == "mock"
    assert "UNTRAINED_FUNCTIONAL_ONLY" in y.generator_version
    y.validate(inputs)
    assert len(y.checkpoint_hash) == 64


def test_no_real_generator_fallback():
    with pytest.raises(NotImplementedError):
        generator_adapter("real")
    with pytest.raises(ValueError):
        ExistingGeneratorAdapter("/missing.pt")
    x = MockSpatialProvider(tensor_test_only=True).build()
    y = MockGenerator().generate(x)
    assert y.generator_version == "MOCK_OVERLAY_NOT_GAN"


def test_virtual_training_is_disabled():
    """가짜 데이터 학습은 허용하지 않고 실제 기준선 경로를 안내합니다."""
    with pytest.raises(ValueError, match="가상 데이터 학습"):
        smoke_train(MockSpatialProvider(tensor_test_only=True).build())
