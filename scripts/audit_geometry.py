"""Compare source BBoxes and independent raster/analytic coordinate transforms."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from hcgan.common import ROOT
from hcgan.geometry import bbox, crop_resize, transform_box

instances = pd.read_csv(ROOT / "manifests/gan_defect_instances.csv")
source = pd.read_csv(ROOT / "manifests/source.csv", keep_default_na=False)
source["image_id"] = source.image_id.astype(str)
lookup = source.set_index("image_id")
old = pd.read_csv(Path.home() / "MV/outputs/filename_class_resolution_v1/defect_bboxes.csv")
rows = []
for image_id, g in instances.groupby("image_id"):
    ref = lookup.loc[str(image_id)]
    prior = old[old.image_path.eq(ref.image_path)]
    new_boxes = {tuple(json.loads(x)) for x in g.bbox}
    old_boxes = {tuple(map(int, x)) for x in prior[["x0", "y0", "x1", "y1"]].to_numpy()}
    rows.append(
        {
            "image_id": image_id,
            "components": len(new_boxes),
            "old_components": len(old_boxes),
            "exact_bbox_set_equal": new_boxes == old_boxes,
        }
    )
pd.DataFrame(rows).to_csv(ROOT / "reports/bbox_source_comparison.csv", index=False)
transforms = []
for row in instances.to_dict("records"):
    ref = lookup.loc[str(row["image_id"])]
    box = json.loads(row["bbox"])
    # Test raster support vs analytic XYXY at independent output resolutions.
    for size in [64, 128, 256, 448]:
        native = np.zeros((int(ref.height), int(ref.width)), bool)
        native[box[1] : box[3], box[0] : box[2]] = 1
        crop = [0, 0, int(ref.width), int(ref.height)]
        analytic = transform_box(box, crop, [size, size])
        raster = crop_resize(native, crop, size, True) > 0
        if raster.any():
            error = float(np.max(np.abs(np.array(bbox(raster)) - analytic)))
            status = "PASS" if error <= 1.00001 else "FAIL"
        else:
            error = None
            status = "SUBPIXEL_VANISHED_NEAREST; USE_MAXPOOL_FOR_CONDITION"
        transforms.append(
            {
                "instance_id": row["instance_id"],
                "target_size": size,
                "max_bbox_error_pixels": error,
                "status": status,
            }
        )
pd.DataFrame(transforms).to_csv(ROOT / "reports/heatmap_coordinate_validation.csv", index=False)
print("source bbox", sum(r["exact_bbox_set_equal"] for r in rows), "/", len(rows))
print(pd.DataFrame(transforms).status.value_counts().to_dict())
