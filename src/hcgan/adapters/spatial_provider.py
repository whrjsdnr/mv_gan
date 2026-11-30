"""개발자 B가 개발자 A의 대응 알고리즘을 기다리지 않도록 하는 명시적 Mock 제공자입니다."""

import cv2
import numpy as np
import torch

from hcgan.common import digest
from hcgan.contracts import (
    HEATMAP_CHANNELS,
    VIEWS,
    MultiViewGANInput,
    MultiViewProduct,
    SharedDefectCondition,
    ViewDefectCondition,
)
from hcgan.data import source
from hcgan.geometry import bbox, read, roi_candidate
from hcgan.morphology import generate


class MockSpatialProvider:
    """명시적 디버그 Provider입니다. 일반 실행은 실제 영상/관측 마스크만 사용합니다."""

    def __init__(
        self,
        size=64,
        latent_dim=None,
        seed=42,
        product=None,
        data_root=None,
        tensor_test_only=False,
    ):
        self.tensor_test_only = tensor_test_only
        self.size = size
        from hcgan.common.config import load_contract_config

        self.latent_dim = latent_dim or load_contract_config()["latent_dim"]
        self.seed = seed
        self.product = product
        self.data_root = data_root
        if product is not None:
            product.validate()
            if product.product_label != "OK" or data_root is None:
                raise ValueError("실제 영상 Mock은 정상 5시점 제품과 --data-root가 필요합니다.")

    def build(self):
        """한 번에 RGB 다섯 장을 적재하지 않고 load_view(j) 함수를 전달합니다."""
        if not self.tensor_test_only:
            # 일반 실행은 실제 정상 영상과 실제 NG 마스크만 사용합니다.
            # 아래 숫자 Tensor 생성 코드는 단위 테스트에서만 명시적으로 켤 수 있습니다.
            from .observation_provider import ObservationSpatialProvider

            return ObservationSpatialProvider(
                self.data_root, self.product, self.size, self.latent_dim, self.seed, mode="mock"
            ).build()
        size = self.size
        p = self.product or MultiViewProduct(
            product_id="mock/audiojack/P000",
            category_id=0,
            category_name="audiojack",
            split="train",
            view_ids=VIEWS,
            image_paths=tuple(f"mock/audiojack/P000/mock_{v}.png" for v in VIEWS),
            mask_paths=(None,) * 5,
            roi_paths=(None,) * 5,
            image_shapes=((size, size),) * 5,
            product_label="OK",
            view_labels=("OK",) * 5,
            annotation_status=("KNOWN_NORMAL",) * 5,
            manifest_hash=digest("MOCK_FIXTURE"),
            scope="MOCK",
        )

        def load(j):
            if self.product is not None:
                image = read(source(self.data_root, p.image_paths[j]))
                image = (
                    cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
                    / 255
                )
            else:
                # 가상 정상 영상은 기능 테스트용입니다. Real-IAD 학습 결과가 아닙니다.
                image = np.full((size, size, 3), 0.45, np.float32)
                image[:, :, j % 3] += 0.04
            return torch.tensor(image.transpose(2, 0, 1))[None]

        mask = generate("ellipse", size=size, width=2, seed=self.seed)
        # category0의 기존 불량 ID는 0입니다. 실제 제품은 보존된 분류표에서 찾습니다.
        cid = 0
        if self.product is not None:
            import json

            from hcgan.common import ROOT

            mapping = json.loads((ROOT / "manifests/taxonomy.json").read_text())["name_to_id"]
            cid = min(
                v
                for k, v in mapping.items()
                if k.startswith(p.category_name + "/") and not k.endswith("/OK")
            )
        shared = SharedDefectCondition(
            defect_instance_id="MOCK-" + digest([p.product_id, self.seed])[:12],
            category_id=p.category_id,
            defect_class_id=cid,
            novel_defect_id=None,
            generation_policy="rare",
            surface_region="MOCK_CENTER",
            canonical_position=(0.5, 0.5),
            canonical_mask=mask,
            size=float(mask.mean()),
            orientation=0,
            intensity=0.5,
            morphology_type="ellipse",
            latent_seed=self.seed,
            geometry_status="MOCK",
        )
        conditions = []
        statuses = ["VISIBLE", "PARTIALLY_VISIBLE", "NOT_VISIBLE", "UNKNOWN", "VISIBLE"]
        for j, status in enumerate(statuses):
            roi = np.ones((size, size), bool)
            if self.product is not None:
                # 실제 ROI 후보 계산이 실패하면 실패를 알립니다. 전체 사각형으로 자동 대체하지 않습니다.
                native = read(source(self.data_root, p.image_paths[j]))
                roi = (
                    cv2.resize(
                        roi_candidate(native).astype(np.uint8), (size, size), interpolation=0
                    )
                    > 0
                )
            target = (
                mask.copy() if status in ["VISIBLE", "PARTIALLY_VISIBLE"] else np.zeros_like(mask)
            )
            if self.product is not None and status in ["VISIBLE", "PARTIALLY_VISIBLE"]:
                # 명시적 Mock의 예시 규칙: 각 ROI 안에서 따로 마스크를 그립니다.
                # 실제 투영의 실패를 감추는 대체 결과가 아니며 시점 대응을 주장하지 않습니다.
                distance = cv2.distanceTransform(roi.astype(np.uint8), cv2.DIST_L2, 3)
                cy, cx = np.unravel_index(distance.argmax(), distance.shape)
                target = np.zeros_like(mask, dtype=np.uint8)
                cv2.ellipse(target, (int(cx), int(cy)), (max(1, size // 8), 2), 0, 0, 360, 1, -1)
                target = (target > 0) & roi
                if not target.any():
                    raise ValueError("후보 ROI가 없어 Mock 예시도 생성할 수 없습니다.")
            heat = np.zeros((len(HEATMAP_CHANNELS), 64, 64), np.float32)
            r64 = cv2.resize(roi.astype(np.uint8), (64, 64), interpolation=0)
            heat[0] = 0.1 * r64
            heat[1] = r64
            heat[2] = 0.81 * r64
            heat[3] = 0
            heat[4] = r64
            h, w = p.image_shapes[j]
            box = (0, 0, int(w), int(h))
            conditions.append(
                ViewDefectCondition(
                    view_id=VIEWS[j],
                    visibility_status=status,
                    visibility_confidence=0 if status == "UNKNOWN" else 0.5,
                    target_mask=target,
                    roi_mask=roi,
                    heatmap=heat,
                    target_bbox=tuple(bbox(target)) if target.any() else None,
                    patch_bbox=box,
                    projected_position=(size / 2, size / 2),
                    projected_size=float(target.mean()),
                    projected_orientation=0,
                    projection_method="MOCK_ROI_FIT_NOT_GEOMETRY",
                    projection_confidence=0,
                    coordinate_transform={
                        "format": "XYXY_EXCLUSIVE",
                        "frame": "PATCH",
                        "heatmap_frame": "FULL_IMAGE_NORMALIZED",
                        "geometry_status": "MOCK",
                        "patch_bbox": list(box),
                        "original_shape": [int(h), int(w)],
                        "original_to_patch": [[size / w, 0, 0], [0, size / h, 0], [0, 0, 1]],
                    },
                )
            )
        z = torch.randn(1, self.latent_dim, generator=torch.Generator().manual_seed(self.seed))
        result = MultiViewGANInput(
            products=(p,),
            shared_conditions=(shared,),
            view_conditions=(tuple(conditions),),
            shared_latent=z,
            view_ids=torch.arange(5)[None],
            visibility=torch.tensor([[1.0, 0.5, 0.0, 0.0, 1.0]]),
            visibility_valid=torch.tensor([[True, True, True, False, True]]),
            category_ids=torch.tensor([p.category_id]),
            defect_class_ids=torch.tensor([cid]),
            manifest_hash=p.manifest_hash,
            provider_mode="mock",
            load_view=load,
        )
        return result.validate(self.latent_dim)


def spatial_provider(mode, **kwargs):
    """real/existing 미완료를 Mock으로 바꾸지 않습니다. 호출자가 mock을 명시해야 합니다."""
    if mode == "mock":
        return MockSpatialProvider(**kwargs)
    if mode == "existing":
        from .observation_provider import ObservationSpatialProvider

        return ObservationSpatialProvider(mode="existing", **kwargs)
    if mode == "real":
        raise NotImplementedError(
            "NOT_IMPLEMENTED: 실제 시점 간 대응 Provider는 개발자 A의 연구 과제입니다. 자동 Mock 대체는 없습니다."
        )
    raise ValueError("provider는 mock/existing/real 중 하나여야 합니다.")
