"""숫자 배열은 좌표·보간 경계의 단위검사에만 사용하며 학습 자료로 저장하지 않습니다."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from hcgan.spatial.scn.preprocess import localize_heatmap, normalized_bbox, transform


def test_direct_448_matches_frozen_rgb_policy():
    rgb = np.arange(90 * 120 * 3, dtype=np.uint8).reshape(90, 120, 3)
    mask = np.zeros((90, 120), bool)
    mask[30:40, 40:55] = 1
    image, m, roi, meta = transform(rgb, mask, np.ones_like(mask), [10, 20, 110, 80])
    expected = F.interpolate(
        torch.tensor(rgb[20:80, 10:110].transpose(2, 0, 1), dtype=torch.float32)[None] / 255,
        size=(448, 448),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    torch.testing.assert_close(image, expected, rtol=0, atol=0)
    assert image.shape == (1, 3, 448, 448) and m.shape == roi.shape == (1, 1, 448, 448)
    matrix = np.array(meta["original_to_patch"])
    np.testing.assert_allclose(matrix @ np.array([10, 20, 1]), [0, 0, 1])
    np.testing.assert_allclose(matrix @ np.array([110, 80, 1]), [448, 448, 1])
    assert normalized_bbox(m[0, 0].numpy())[1]
    with pytest.raises(ValueError, match="448"):
        transform(rgb, mask, mask, [0, 0, 120, 90], size=64)


def test_nearest_tiny_mask_loss_is_explicit():
    rgb = np.zeros((1024, 1024, 3), np.uint8)
    mask = np.zeros((1024, 1024), bool)
    mask[1, 1] = True
    _, m, _, meta = transform(rgb, mask, np.ones_like(mask), [0, 0, 1024, 1024])
    assert meta["mask_erased"] and not m.any()
    assert meta["mask_pixels_before"] == 1 and meta["mask_pixels_448"] == 0


def test_prior_reprojection_uses_original_crop_coordinates():
    heat = np.zeros((5, 64, 64), np.float32)
    heat[:, 20:30, 30:40] = 1
    local = localize_heatmap(heat, [1024, 1024], [480, 320, 640, 480], grid=64)
    assert local.shape == (5, 64, 64) and np.all(local == 1)
