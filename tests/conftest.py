import os
from pathlib import Path

for k, v in {
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "MPLCONFIGDIR": str(Path(__file__).resolve().parents[1] / ".cache/matplotlib"),
}.items():
    os.environ[k] = v

import pytest
import torch

from hcgan.common import setup

setup(42, 2)


@pytest.fixture
def batch():
    normal = torch.rand(1, 3, 64, 64) * 0.6 + 0.2
    mask = torch.zeros(1, 1, 64, 64)
    mask[:, :, 24:36, 20:40] = 1
    return {
        "normal": normal,
        "mask": mask,
        "heat": torch.rand(1, 5, 64, 64),
        "ids": torch.tensor([[0, 0, 2, 0]]),
        "continuous": torch.tensor([[0.06, 0.0, 1.0, 0.5]]),
        "z": torch.randn(1, 8),
    }
