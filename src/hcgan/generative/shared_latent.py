"""제품마다 하나의 latent를 생성하고 다섯 시점이 같은 Tensor를 재사용합니다."""

import torch


def shared_latent(batch=1, dimension=8, seed=42):
    """시점별로 다시 난수를 뽑지 않습니다. 시점 차이는 View Embedding이 담당합니다."""
    return torch.randn(batch, dimension, generator=torch.Generator().manual_seed(seed))
