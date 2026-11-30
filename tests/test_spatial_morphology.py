import numpy as np
import pytest

from hcgan.morphology import generate, transform
from hcgan.spatial import POLICIES, accumulate, sample, weights


def maps():
    roi = np.zeros((64, 64), bool)
    roi[6:58, 6:58] = 1
    m = np.zeros_like(roi)
    m[20:24, 20:24] = 1
    return accumulate([(m, roi)] * 6 + [(None, roi)])


def test_heatmap_counts_unknown():
    h = maps()
    assert h["occupancy_positive"][20, 20] == 6
    assert h["occupancy_known"][20, 20] == 6
    assert h["occupancy_unknown"][20, 20] == 1
    assert h["defect_probability"][20, 20] == 1
    assert np.isnan(h["defect_probability"][0, 0])
    assert not h["unseen_region_map"][20, 20]
    assert h["unseen_region_map"][30, 30]


@pytest.mark.parametrize("policy", POLICIES)
def test_sampling_full_footprint_reproducible(policy):
    h = maps()
    allowed = np.ones((64, 64), bool)
    allowed[:, :10] = 0
    footprint = np.ones((3, 3), bool)
    xy = sample(h, policy, footprint, allowed, seed=10, count=200)
    np.testing.assert_array_equal(xy, sample(h, policy, footprint, allowed, seed=10, count=200))
    for x, y in xy:
        assert (
            h["roi_mask"][y - 1 : y + 2, x - 1 : x + 2] & allowed[y - 1 : y + 2, x - 1 : x + 2]
        ).all()
        assert (h["occupancy_known"][y - 1 : y + 2, x - 1 : x + 2] > 0).all()


def test_frequency_distribution():
    h = maps()
    h["defect_probability"][20:24, 20:24] = np.arange(1, 17).reshape(4, 4) / 16
    target = weights(h, "frequency")
    xy = sample(h, "frequency", seed=5, count=30000)
    observed = np.zeros((64, 64))
    np.add.at(observed, (xy[:, 1], xy[:, 0]), 1)
    assert np.abs(observed / observed.sum() - target / target.sum()).sum() < 0.04


def test_no_valid_region_and_unknown_exclusion():
    h = maps()
    with pytest.raises(ValueError, match="No valid"):
        sample(h, "random", allowed=np.zeros((64, 64), bool))
    h["occupancy_known"][:] = 0
    with pytest.raises(ValueError):
        sample(h, "rare")


@pytest.mark.parametrize(
    "kind", ["ellipse", "polyline", "bezier", "branching", "polygon", "perlin", "compound"]
)
def test_morphology(kind):
    a = generate(kind, 64, 42)
    assert a.shape == (64, 64) and a.dtype == bool and a.any()
    np.testing.assert_array_equal(a, generate(kind, 64, 42))


def test_mask_transform():
    m = generate("ellipse")
    assert transform(m, scale=0.5).sum() < m.sum()
    assert transform(m, operation="dilate").sum() > m.sum()
    assert transform(m, operation="erode").sum() < m.sum()
    np.testing.assert_array_equal(transform(m, elastic=5, seed=3), transform(m, elastic=5, seed=3))


def test_region_class_area_and_even_footprint():
    from hcgan.regions import allowed_region

    h = maps()
    region = np.zeros((64, 64), bool)
    region[10:50, 10:50] = 1
    rules = [
        {
            "category": "x",
            "view": "C1",
            "region_id": "body",
            "allowed_defect_classes": [2],
            "minimum_area": 0.01,
            "maximum_area": 0.1,
            "status": "PROPOSED",
        }
    ]
    allowed, status = allowed_region(
        h["roi_mask"], {"body": region}, rules, "x", "C1", 2, area=0.03
    )
    assert status == "REVIEW_REQUIRED"
    assert not allowed[:10].any()
    assert not allowed_region(h["roi_mask"], {"body": region}, rules, "x", "C1", 3)[0].any()
    footprint = np.ones((4, 6), bool)
    for x, y in sample(h, "random", footprint, allowed, count=200):
        assert allowed[y - 2 : y + 2, x - 3 : x + 3].all()


def test_asymmetric_whole_mask_avoids_roi_hole():
    h = maps()
    h["roi_mask"][30:34, 30:34] = False
    h["occupancy_known"][30:34, 30:34] = 0
    footprint = np.zeros((7, 5), bool)
    footprint[1:7, 1] = 1
    footprint[1, 1:5] = 1
    for x, y in sample(h, "random", footprint=footprint, count=500):
        yy, xx = np.nonzero(footprint)
        assert h["roi_mask"][yy + y - 3, xx + x - 2].all()
        assert (h["occupancy_known"][yy + y - 3, xx + x - 2] > 0).all()
