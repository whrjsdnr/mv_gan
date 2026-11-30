"""Explicit XYXY-exclusive transforms, conservative ROI and mask semantics."""

import re
from pathlib import Path

import cv2
import numpy as np
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize


def parse_path(path):
    p = Path(path)
    match = re.search(r"_C([1-5])_", p.name)
    if not match or len(p.parts) < 4:
        raise ValueError(f"Invalid Real-IAD image path: {path}")
    return {"category": p.parts[0], "product_id": p.parent.as_posix(), "view": "C" + match[1]}


def read(path, gray=False):
    a = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if a is None:
        raise ValueError(f"Unreadable image: {path}")
    return a if gray else cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


def decode_mask(raw, value_classes=None):
    if raw.ndim != 2:
        raise ValueError("Expected grayscale mask; RGB semantic masks require explicit adapter")
    if value_classes is not None:
        unknown = set(np.unique(raw)) - {0} - set(value_classes)
        if unknown:
            raise ValueError(f"Unmapped semantic values: {unknown}")
        return {int(cid): raw == value for value, cid in value_classes.items()}
    # Existing reviewed Real-IAD policy: antialiased grayscale support, not class IDs.
    return raw > 0


def coarse(mask, size=64):
    y, x = np.nonzero(mask)
    out = np.zeros((size, size), bool)
    out[
        np.minimum(y * size // mask.shape[0], size - 1),
        np.minimum(x * size // mask.shape[1], size - 1),
    ] = True
    return out


def roi_candidate(image):
    """Border-color distance candidate. Requires manual review; never a physical surface claim."""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    distance = np.linalg.norm(lab - np.median(border, axis=0), axis=2)
    normalized = np.uint8(np.clip(distance, 0, 255))
    _, m = cv2.threshold(normalized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        raise ValueError("No candidate product ROI; manual ROI required")
    m = labels == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if m.mean() < 0.01 or m.mean() > 0.98:
        raise ValueError("Unreliable ROI coverage; manual ROI required")
    return m


def bbox(mask):
    y, x = np.nonzero(mask)
    if not len(x):
        raise ValueError("Empty mask has no BBox")
    return [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)]


def transform_box(box, crop, target):
    b = np.asarray(box, float).reshape(2, 2)
    c = np.asarray(crop, float)
    if np.any(c[2:] <= c[:2]):
        raise ValueError("Invalid crop")
    b = (b - c[:2]) * np.asarray(target) / (c[2:] - c[:2])
    return np.clip(b, 0, np.asarray(target)).ravel().tolist()


def patch_box(center, size, shape):
    h, w = shape
    if size > min(h, w):
        raise ValueError("Patch exceeds image")
    x, y = center
    x = int(np.clip(x - size // 2, 0, w - size))
    y = int(np.clip(y - size // 2, 0, h - size))
    return [x, y, x + size, y + size]


def crop_resize(a, box, size, mask=False):
    x0, y0, x1, y1 = map(int, box)
    return cv2.resize(
        a[y0:y1, x0:x1].astype(np.float32),
        (size, size),
        interpolation=cv2.INTER_NEAREST if mask else cv2.INTER_AREA,
    )


def instances(mask):
    results = []
    for r in regionprops(label(mask, connectivity=2)):
        m = r.image
        sk = int(skeletonize(m).sum())
        y0, x0, y1, x1 = r.bbox
        results.append(
            {
                "mask_area": int(r.area),
                "bbox": [x0, y0, x1, y1],
                "centroid": [float(r.centroid[1]), float(r.centroid[0])],
                "perimeter": float(r.perimeter),
                "aspect_ratio": (x1 - x0) / (y1 - y0),
                "orientation": float(r.orientation),
                "circularity": float(4 * np.pi * r.area / max(r.perimeter**2, 1)),
                "solidity": float(r.solidity),
                "skeleton_length": sk,
                "estimated_width": float(r.area / max(sk, 1)),
            }
        )
    return results


def valid_patch_sizes(mask, roi, box, sizes=(64, 128, 256)):
    valid = []
    for size in sizes:
        m = crop_resize(mask, box, size, True) > 0
        r = crop_resize(roi, box, size, True) > 0
        if m.any() and not (m & ~r).any():
            valid.append(size)
    return valid
