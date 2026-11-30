"""Explicit region rules are candidates until physically reviewed."""

import numpy as np


def allowed_region(
    roi, region_masks, rules, category, view, class_id, area=None, orientation=None, intensity=None
):
    allowed = roi.astype(bool).copy()
    applicable = [r for r in rules if r["category"] == category and r["view"] == view]
    if not applicable:
        return allowed, "REVIEW_REQUIRED"
    union = np.zeros_like(allowed)
    statuses = []
    for r in applicable:
        if class_id in r.get("forbidden_defect_classes", []):
            continue
        classes = r.get("allowed_defect_classes", [])
        if classes and class_id not in classes:
            continue
        if area is not None and not r.get("minimum_area", 0) <= area <= r.get("maximum_area", 1):
            continue
        if (
            intensity is not None
            and not r.get("intensity_range", [0, 1])[0]
            <= intensity
            <= r.get("intensity_range", [0, 1])[1]
        ):
            continue
        if orientation is not None and "allowed_orientation" in r:
            lo, hi = r["allowed_orientation"]
            if not lo <= orientation <= hi:
                continue
        key = r["region_id"]
        if key not in region_masks:
            raise ValueError(f"Missing explicit region mask: {key}")
        mask = region_masks[key].astype(bool)
        if mask.shape != roi.shape:
            raise ValueError("Region coordinate shape mismatch")
        union |= mask
        statuses.append(r.get("status", "REVIEW_REQUIRED"))
    return allowed & union, "APPROVED" if statuses and all(
        s == "APPROVED" for s in statuses
    ) else "REVIEW_REQUIRED"
