"""정상 5시점 영상과 실제 NG 관측 마스크를 연결합니다. 신규 투영 정답을 만들지 않습니다."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from hcgan.common import ROOT, digest
from hcgan.contracts import VIEWS, MultiViewGANInput, SharedDefectCondition, ViewDefectCondition
from hcgan.data import source
from hcgan.geometry import bbox, coarse, decode_mask, read, roi_candidate
from hcgan.spatial.multiview_dataset import load_products


class ObservationSpatialProvider:
    """실제 관측을 입력 계약으로 전달하는 기준 Adapter입니다.

    서로 다른 정상/NG 제품은 비대응입니다. 같은 NG 제품의 서로 다른 시점 마스크도
    같은 물리 불량 인스턴스라는 증거는 없습니다. 따라서 geometry는 APPROXIMATE입니다.
    """

    def __init__(
        self, data_root=None, product=None, size=64, latent_dim=8, seed=42, mode="existing"
    ):
        if data_root is None:
            raise ValueError("가상 이미지 대신 실제 --data-root를 지정하세요.")
        self.root = Path(data_root)
        self.size = size
        self.latent_dim = latent_dim
        self.seed = seed
        self.mode = mode
        self.products = load_products()
        self.normal = product or next(p for p in self.products if p.product_label == "OK")
        if self.normal.product_label != "OK":
            raise ValueError("입력은 실제 정상 5시점 제품이어야 합니다.")

    def build(self):
        """실제 mask 전체가 정상 ROI 안에 들어가는 관측 조합만 선택합니다. 불가하면 실패합니다."""
        p = self.normal
        size = self.size
        rois = []
        for path in p.image_paths:
            roi = roi_candidate(read(source(self.root, path)))
            rois.append(cv2.resize(roi.astype(np.uint8), (size, size), interpolation=0) > 0)
        donor = None
        masks = None
        statuses = None
        candidates = [
            x
            for x in self.products
            if x.category_name == p.category_name and x.product_label == "NG"
        ]
        # 누락 주석을 실제로 검사하도록 관측 마스크 수가 적은 실제 제품부터 확인합니다.
        candidates.sort(key=lambda x: sum(path is not None for path in x.mask_paths))
        for d in candidates:
            proposed = []
            visibility = []
            valid = True
            for j, path in enumerate(d.mask_paths):
                mask = np.zeros((size, size), bool)
                state = "UNKNOWN"
                if path:
                    raw = decode_mask(read(source(self.root, path), True))
                    mask = coarse(raw, size)  # 어떤 양성 픽셀도 임의로 지워 버리지 않습니다.
                    state = "VISIBLE" if raw.any() else "NOT_VISIBLE"
                if (mask & ~rois[j]).any():
                    valid = False
                proposed.append(mask)
                visibility.append(state)
            if valid and any(m.any() for m in proposed):
                donor = d
                masks = proposed
                statuses = visibility
                break
        if donor is None:
            raise ValueError(
                f"{p.category_name} 정상/실제 NG 마스크의 전체 ROI 조건을 만족하는 Fixture 조합이 없습니다. 다른 품목을 명시하세요."
            )
        table = pd.read_csv(ROOT / "tests/fixtures/multiview/fixture_views.csv")
        ids = table[table.product_id.eq(donor.product_id)].class_id.unique()
        if len(ids) != 1:
            raise ValueError("복수 클래스의 동일 불량 연결은 아직 구현하지 않았습니다.")
        cid = int(ids[0])
        anchor = next(m for m in masks if m.any())
        yy, xx = np.nonzero(anchor)
        shared = SharedDefectCondition(
            defect_instance_id="DEV_OBSERVATION_SET_" + digest(donor.product_id)[:12],
            category_id=p.category_id,
            defect_class_id=cid,
            novel_defect_id=None,
            generation_policy="frequency",
            surface_region="OBSERVED_UNREGISTERED",
            canonical_position=(float(xx.mean() / size), float(yy.mean() / size)),
            canonical_mask=anchor,
            size=float(anchor.mean()),
            orientation=0,
            intensity=0.5,
            morphology_type="EXISTING_GT_SUPPORT",
            latent_seed=self.seed,
            geometry_status="APPROXIMATE",
        )
        conditions = []
        for j, state in enumerate(statuses):
            heatpath = ROOT / f"artifacts/team/fixture_heatmaps/{p.category_name}/{VIEWS[j]}.npz"
            if not heatpath.exists():
                raise ValueError(
                    "실제 Fixture 히트맵이 없습니다. spatial analyze-multiview --data-root를 먼저 실행하세요."
                )
            with np.load(heatpath) as z:
                heat = np.stack(
                    [
                        z[key]
                        for key in [
                            "defect_probability",
                            "confidence_map",
                            "rare_region_map",
                            "unseen_region_map",
                            "roi_mask",
                        ]
                    ]
                ).astype(np.float32)
            m = masks[j]
            h, w = p.image_shapes[j]
            box = (0, 0, int(w), int(h))
            pos = None
            if m.any():
                yy, xx = np.nonzero(m)
                pos = (float(xx.mean()), float(yy.mean()))
            conditions.append(
                ViewDefectCondition(
                    view_id=VIEWS[j],
                    visibility_status=state,
                    visibility_confidence=0 if state == "UNKNOWN" else 1,
                    target_mask=m,
                    roi_mask=rois[j],
                    heatmap=heat,
                    target_bbox=tuple(bbox(m)) if m.any() else None,
                    patch_bbox=box,
                    projected_position=pos,
                    projected_size=float(m.mean()),
                    projected_orientation=None,
                    projection_method="EXISTING_GT_COORDINATES_UNREGISTERED",
                    projection_confidence=0,
                    coordinate_transform={
                        "format": "XYXY_EXCLUSIVE",
                        "frame": "PATCH",
                        "heatmap_frame": "FULL_IMAGE_NORMALIZED",
                        "geometry_status": "APPROXIMATE",
                        "patch_bbox": list(box),
                        "original_shape": [int(h), int(w)],
                        "original_to_patch": [[size / w, 0, 0], [0, size / h, 0], [0, 0, 1]],
                        "source_defect_product_id": donor.product_id,
                        "same_physical_instance_verified": False,
                    },
                )
            )

        def load(j):
            image = read(source(self.root, p.image_paths[j]))
            image = (
                cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
                / 255
            )
            return torch.tensor(image.transpose(2, 0, 1))[None]

        inputs = MultiViewGANInput(
            products=(p,),
            shared_conditions=(shared,),
            view_conditions=(tuple(conditions),),
            shared_latent=torch.randn(
                1, self.latent_dim, generator=torch.Generator().manual_seed(self.seed)
            ),
            view_ids=torch.arange(5)[None],
            visibility=torch.tensor([[1.0 if s == "VISIBLE" else 0.0 for s in statuses]]),
            visibility_valid=torch.tensor([[s != "UNKNOWN" for s in statuses]]),
            category_ids=torch.tensor([p.category_id]),
            defect_class_ids=torch.tensor([cid]),
            manifest_hash=p.manifest_hash,
            provider_mode=self.mode,
            load_view=load,
        )
        return inputs.validate(self.latent_dim)
