import numpy as np
import pandas as pd
import pytest

from hcgan.data import source, validate_split
from hcgan.geometry import (
    bbox,
    coarse,
    crop_resize,
    decode_mask,
    instances,
    parse_path,
    patch_box,
    transform_box,
)


def test_source_security(tmp_path):
    (tmp_path / "ok").write_text("x")
    assert source(tmp_path, "ok").is_file()
    with pytest.raises(ValueError):
        source(tmp_path, "../outside")
    with pytest.raises(ValueError):
        source(tmp_path, "missing.jpg")


def test_product_view_and_mask_matching():
    p = "toothbrush/NG/CH/S0001/toothbrush_0001_NG_CH_C5_202309.jpg"
    assert parse_path(p) == {
        "category": "toothbrush",
        "product_id": "toothbrush/NG/CH/S0001",
        "view": "C5",
    }
    assert p[:-4] + ".png" == "toothbrush/NG/CH/S0001/toothbrush_0001_NG_CH_C5_202309.png"
    with pytest.raises(ValueError):
        parse_path("bad.jpg")


def test_multigray_support_and_semantic_preservation():
    raw = np.array([[0, 1, 127, 255]], np.uint8)
    np.testing.assert_array_equal(decode_mask(raw), [[False, True, True, True]])
    classes = decode_mask(raw, {1: 7, 127: 8, 255: 9})
    assert set(classes) == {7, 8, 9}
    assert not np.any(classes[7] & classes[8])
    with pytest.raises(ValueError):
        decode_mask(raw, {1: 7})
    assert raw.tolist() == [[0, 1, 127, 255]]


def test_split_leakage():
    d = pd.DataFrame(
        {
            "image_path": ["a", "b"],
            "product_id": ["p", "p"],
            "split": ["train", "test"],
            "view": ["C1", "C2"],
        }
    )
    with pytest.raises(ValueError, match="leakage"):
        validate_split(d)
    d["split"] = "train"
    validate_split(d)


def test_bbox_transform_and_patch_alignment():
    mask = np.zeros((100, 200), bool)
    mask[20:40, 50:70] = 1
    assert bbox(mask) == [50, 20, 70, 40]
    assert transform_box(bbox(mask), [40, 10, 140, 60], [200, 100]) == [20, 20, 60, 60]
    crop = crop_resize(mask, [40, 10, 140, 60], 100, True) > 0
    assert bbox(crop) == [10, 20, 30, 60]
    assert patch_box((0, 0), 64, (100, 200)) == [0, 0, 64, 64]


def test_coarse_retains_single_pixel():
    m = np.zeros((1024, 1024), bool)
    m[513, 257] = 1
    c = coarse(m)
    assert c.sum() == 1 and c[32, 16]


def test_components_morphometry():
    m = np.zeros((40, 40), bool)
    m[5:10, 3:15] = 1
    m[20:25, 25:30] = 1
    r = instances(m)
    assert len(r) == 2 and sum(x["mask_area"] for x in r) == 85
    assert all(x["skeleton_length"] > 0 and x["solidity"] > 0 for x in r)


def test_resolution_specific_roi_aliasing_regression():
    from hcgan.geometry import valid_patch_sizes

    mask = np.zeros((128, 128), bool)
    mask[40:80, 40:80] = 1
    roi = np.ones_like(mask)
    roi[41, 41] = 0
    assert valid_patch_sizes(mask, roi, [0, 0, 128, 128], (64, 128)) == [64]


def test_derived_patch_cannot_cross_internal_validation():
    from hcgan.data import validate_patch_split

    rows = [
        {
            "normal_image": "n",
            "normal_product_id": "np",
            "defect_image": "d",
            "defect_product_id": "dp",
            "category": "x",
            "view": "C1",
            "class_id": 2,
            "mask_path": "m",
            "crop": "[0,0,64,64]",
        }
    ]
    d = pd.DataFrame(
        [
            {
                "image_path": "n",
                "product_id": "np",
                "split": "train",
                "status": "OK",
                "category": "x",
                "view": "C1",
                "class_id": 111,
                "mask_path": "",
            },
            {
                "image_path": "d",
                "product_id": "dp",
                "split": "train",
                "status": "NG",
                "category": "x",
                "view": "C1",
                "class_id": 2,
                "mask_path": "m",
            },
        ]
    )
    validate_patch_split(rows, d)
    d.loc[0, "split"] = "internal_validation"
    with pytest.raises(ValueError, match="leakage"):
        validate_patch_split(rows, d)
