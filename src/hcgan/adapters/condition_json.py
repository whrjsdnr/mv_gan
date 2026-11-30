"""A가 내보낸 수치 계약을 B가 읽습니다. 이미지 파일은 데이터 루트에서 지연 로딩합니다."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from hcgan.contracts import (
    MultiViewGANInput,
    MultiViewProduct,
    SharedDefectCondition,
    ViewDefectCondition,
)
from hcgan.data import source
from hcgan.geometry import crop_resize, read


def load_conditions(path, data_root=None, load_view=None):
    """테스트는 명시적 loader를 전달할 수 있습니다. 로딩 실패 시 Mock으로 대체하지 않습니다."""
    data = json.loads(Path(path).read_text())
    products = []
    for row in data["products"]:
        for key in [
            "view_ids",
            "image_paths",
            "mask_paths",
            "roi_paths",
            "view_labels",
            "annotation_status",
        ]:
            row[key] = tuple(row[key])
        row["image_shapes"] = tuple(tuple(x) for x in row["image_shapes"])
        products.append(MultiViewProduct(**row))
    shared = []
    for row in data["shared_conditions"]:
        row["canonical_position"] = tuple(row["canonical_position"])
        row["canonical_mask"] = np.array(row["canonical_mask"], bool)
        shared.append(SharedDefectCondition(**row))
    batches = []
    for rows in data["view_conditions"]:
        views = []
        for row in rows:
            for key in ["target_mask", "roi_mask"]:
                row[key] = np.array(row[key], bool)
            row["heatmap"] = np.array(row["heatmap"], np.float32)
            for key in ["target_bbox", "patch_bbox", "projected_position"]:
                if row[key] is not None:
                    row[key] = tuple(row[key])
            views.append(ViewDefectCondition(**row))
        batches.append(tuple(views))
    if load_view is None:
        if data_root is None:
            raise ValueError("원본 이미지의 --data-root 또는 명시적 테스트 loader가 필요합니다.")

        def load_view(j):
            images = []
            for p, conditions in zip(products, batches):
                image = read(source(data_root, p.image_paths[j]))
                v = conditions[j]
                h, w = v.target_mask.shape
                # 현재 계약의 국소 Crop은 XYXY exclusive이며 이미지와 마스크에 같은 변환을 씁니다.
                cropped = crop_resize(image, v.patch_bbox, w)
                if h != w:
                    cropped = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_AREA)
                images.append(torch.tensor(cropped.transpose(2, 0, 1) / 255, dtype=torch.float32))
            return torch.stack(images)

    inputs = MultiViewGANInput(
        products=tuple(products),
        shared_conditions=tuple(shared),
        view_conditions=tuple(batches),
        shared_latent=torch.tensor(data["shared_latent"], dtype=torch.float32),
        view_ids=torch.tensor(data["view_ids"]),
        visibility=torch.tensor(data["visibility"]),
        visibility_valid=torch.tensor(data["visibility_valid"], dtype=torch.bool),
        category_ids=torch.tensor([p.category_id for p in products]),
        defect_class_ids=torch.tensor(
            [c.defect_class_id if c.defect_class_id is not None else -1 for c in shared]
        ),
        manifest_hash=data["manifest_hash"],
        provider_mode=data["provider_mode"],
        load_view=load_view,
    )
    return inputs.validate()
